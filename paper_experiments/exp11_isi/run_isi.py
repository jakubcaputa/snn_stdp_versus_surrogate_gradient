"""
Experiment 11 — Inter-Spike Interval (ISI) analysis (idea #3)
============================================================
Adds temporal-coding depth to the representation analysis. Trains the paper's
flagship pair on CIFAR-10, then runs inference at a longer horizon (T_isi) while
recording per-unit binary spike trains, and computes the ISI distribution.

Hypothesis (old report, Fig. 11): STDP fires burst-like (short, sharp-peaked
ISI, low coefficient of variation), whereas SG produces broader, more irregular
ISI (high CV) — i.e. richer temporal expressivity.

    rule=stdp -> Local-64 STDP   (per-location spikes via model._s_local)
    rule=sg   -> SG conv_local_64 (lif1 spikes per timestep)

Usage:
    python paper_experiments/exp11_isi/run_isi.py --rule stdp --dataset cifar --seed 42
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))

from datasets import get_datasets
from models import ModelConfig, PoissonEncoderT
from paper_experiments.exp6_unified.results_io import write_shard
from paper_experiments.exp6_unified.conv_snn_exp6 import LocalConvSTDPSNN
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import (
    _resolve_data_dir, NATIVE_TEMPORAL_DATASETS)
from models import PoissonEncoderT, normalize_weights
from paper_experiments.exp7_sg.sg_models import SGConvLocal
from paper_experiments.exp7_sg.run_sg import set_seed
from paper_experiments.exp8_hybrid.run_hybrid import train_stdp_l1
from paper_experiments.exp9_activity_collapse.run_collapse import build_model_updater
from spikingjelly.activation_based import functional

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

EXPERIMENT  = 'exp11_isi'
N_FILTERS   = 64
T_ISI       = 50          # longer horizon for a meaningful ISI distribution
N_IMAGES    = 32          # test images used for ISI recording
N_UNITS     = 20000       # random subset of units for the ISI computation
EPOCHS_SG   = 30


def train_sg(dataset, config, device, epochs, lif_vth=1.0):
    nf, T = N_FILTERS, config.T
    model = SGConvLocal(config.in_channels, config.input_height, config.input_width,
                        n_filters=nf, n_classes=10, lif_vth=lif_vth).to(device)
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)
    train_set, _ = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset))
    loader = DataLoader(train_set, batch_size=256, shuffle=True, drop_last=True,
                        num_workers=2, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = CosineAnnealingLR(opt, T_max=epochs); crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for imgs, labs in loader:
            imgs, labs = imgs.to(device), labs.to(device); B = imgs.size(0)
            x_seq = encoder(imgs).view(T, B, config.in_channels,
                                       config.input_height, config.input_width)
            opt.zero_grad(); crit(model(x_seq), labs).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
    return model


def train_stdp_generic(arch, dataset, config, device, epochs):
    """Train a baseline STDP model (arch in {conv, conv_local}), return model."""
    model, updater, spec = build_model_updater(arch, 'baseline', config, device)
    encoder = PoissonEncoderT(T=config.T, scale=config.encoder_scale)
    input_dim = config.in_channels * config.input_height * config.input_width
    H, T = N_FILTERS, config.T
    train_set, _ = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset))
    loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                        drop_last=True, num_workers=2, pin_memory=True)
    for _ in range(epochs):
        model.train()
        for imgs, _l in loader:
            imgs = imgs.to(device); B = imgs.size(0)
            spikes_T = encoder(imgs)
            updater.init_traces(B, input_dim, H, device); model.reset()
            for t in range(T):
                x_t = spikes_T[t]; s_t, _ = model(x_t)
                updater.decay_traces(); updater.update_traces_on_spikes(x_t, s_t)
                updater.apply_stdp_batch(x_t, s_t)
            model.flush_ip()
            if spec.norm_type == 'L1':
                normalize_weights(model.W, target_norm=config.weight_norm_target,
                                  dim=0, norm_type='L1')
    return model


@torch.no_grad()
def record_spikes(rule, model, imgs, config, device, arch='conv_local'):
    """Return binary spike-train array [T_ISI, U] for the given images."""
    B = imgs.size(0)
    enc = PoissonEncoderT(T=T_ISI, scale=config.encoder_scale)
    flat = enc(imgs.to(device))                                   # [T_ISI, B, D]
    frames = []
    if rule == 'stdp':
        model.reset()
        for t in range(T_ISI):
            s_t, _ = model(flat[t])
            if arch == 'conv_local':
                frames.append((model._s_local > 0).float().cpu())  # [B*L, nf] per-location
            else:  # global conv: one spike per filter per timestep
                frames.append((s_t > 0).float().cpu())             # [B, nf]
    else:  # sg
        functional.reset_net(model)
        x_seq = flat.view(T_ISI, B, config.in_channels,
                          config.input_height, config.input_width)
        for t in range(T_ISI):
            s = model.lif1(model.conv1(x_seq[t]))                 # [B, nf, H', W']
            frames.append((s > 0).float().reshape(B, -1).cpu())   # [B, nf*H'*W']
    spk = torch.stack(frames, dim=0)                              # [T_ISI, ., units]
    return spk.reshape(T_ISI, -1).numpy()                         # [T_ISI, U]


def isi_stats(spk):
    """spk [T, U] binary -> aggregated ISI list (timesteps) over a unit subset."""
    T, U = spk.shape
    rng = np.random.default_rng(0)
    cols = rng.choice(U, size=min(N_UNITS, U), replace=False)
    isis = []
    for u in cols:
        times = np.flatnonzero(spk[:, u] > 0)
        if times.size >= 2:
            isis.extend(np.diff(times).tolist())
    isis = np.asarray(isis, dtype=float)
    hist = np.bincount(isis.astype(int), minlength=T).tolist() if isis.size else []
    return isis, hist


def run_one(rule, dataset, seed, lif_vth=1.0, arch='conv_local', experiment=EXPERIMENT):
    if dataset in NATIVE_TEMPORAL_DATASETS:
        raise NotImplementedError('exp11 pilot supports frame datasets.')
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)
    t0 = time.time()

    if rule == 'stdp':
        model = train_stdp_generic(arch, dataset, config, device, config.num_epochs_stdp)
        model.eval()
    elif rule == 'sg':
        model = train_sg(dataset, config, device, EPOCHS_SG, lif_vth=lif_vth); model.eval()
    else:
        raise ValueError(rule)

    _, test_set = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset))
    imgs = torch.stack([test_set[i][0] for i in range(N_IMAGES)])
    spk = record_spikes(rule, model, imgs, config, device, arch=arch)
    isis, hist = isi_stats(spk)

    mean_isi = float(isis.mean()) if isis.size else float('nan')
    std_isi = float(isis.std()) if isis.size else float('nan')
    cv_isi = float(std_isi / mean_isi) if isis.size and mean_isi > 0 else float('nan')
    report = {
        'experiment': experiment, 'rule': rule, 'arch': arch, 'dataset': dataset,
        'seed': seed, 'lif_vth': float(lif_vth), 'T_isi': T_ISI, 'n_images': N_IMAGES,
        'isi_mean': mean_isi, 'isi_std': std_isi, 'isi_cv': cv_isi,
        'isi_median': float(np.median(isis)) if isis.size else float('nan'),
        'n_isi': int(isis.size), 'isi_hist': hist,
        'overall_fr': float((spk > 0).mean()), 'train_time_s': time.time() - t0,
    }
    # run_id carries arch (STDP) / V_th (SG) so sweeps do not overwrite shards.
    run_id = (f'isi_stdp_{arch}_{dataset}_s{seed}' if rule == 'stdp'
              else f'isi_sg_vth{lif_vth:g}_{dataset}_s{seed}')
    write_shard(experiment, run_id, report)
    log.info(f'Saved {run_id}: mean_ISI={mean_isi:.2f} CV={cv_isi:.2f} '
             f'n_isi={isis.size} fr={report["overall_fr"]:.4f}')
    return report


def main():
    p = argparse.ArgumentParser(description='Exp11: ISI analysis (idea #3)')
    p.add_argument('--rule', required=True, choices=['stdp', 'sg'])
    p.add_argument('--arch', default='conv_local', choices=['conv', 'conv_local'],
                   help='STDP arch: conv = global, conv_local = per-location. '
                        '(SG always uses conv_local.)')
    p.add_argument('--dataset', default='cifar', choices=['cifar', 'mnist'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lif_vth', type=float, default=1.0,
                   help='SG LIF threshold; raise to throttle SG firing toward '
                        "STDP's rate (matched-rate control).")
    p.add_argument('--experiment', default=EXPERIMENT)
    args = p.parse_args()
    run_one(args.rule, args.dataset, args.seed, lif_vth=args.lif_vth,
            arch=args.arch, experiment=args.experiment)


if __name__ == '__main__':
    main()
