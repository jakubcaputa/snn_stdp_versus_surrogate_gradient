"""
Experiment 8 — Hybrid: frozen Local-STDP front-end + Surrogate-Gradient head
============================================================================
NE1. Tests the paper's central "division of labour" recommendation
(Discussion / Conclusion): use *local* STDP for the first representation and
gradient descent for the rest. The earlier exp4 hybrid used a *global FC*
STDP front-end (the weak extractor of Fig. 1) and found it useless; this
experiment instead freezes the *strong* Local-STDP L1 (Finding 9) and trains
SG layers on top.

Pipeline per run:
  1. Train a baseline Local-STDP L1 (LocalConvSTDPSNN, exp6 machinery), freeze.
  2. Copy its conv filters into an SG model's conv1 and freeze conv1.
  3. Train the remaining SG layers end-to-end (Adam + CE + BPTT, ATan surrogate).
  4. Report end-to-end acc, LR-readout acc (fair STDP metric), eff-rank, SOPs.

Two heads (arch):
  linear : frozen STDP-L1 -> ATan-LIF -> GAP -> Linear        (SGConvLocal, conv1 frozen)
           => "frozen STDP features + SG linear head"
  conv   : frozen STDP-L1 -> ATan-LIF -> Conv2d -> ATan-LIF -> GAP -> Linear
           (SGConv2Local, conv1 frozen)  => the depth-fix hybrid: does SG-on-top
           repair STDP's multi-layer ceiling (Finding 16)?

Comparison baselines already on disk (no rerun needed):
  - SG from scratch : exp7_sg shards (conv_local_64 / conv2_local)
  - STDP only       : exp6_local_v2 shards (baseline)

Usage:
    python paper_experiments/exp8_hybrid/run_hybrid.py \
        --arch conv --dataset cifar --seeds 42 123 777

    arch choices: linear, conv          dataset choices: mnist, cifar, nmnist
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
from models import ModelConfig, PoissonEncoderT, normalize_weights
from paper_experiments.shared.metrics import (full_representation_report,
                                               synaptic_operations)
from paper_experiments.exp6_unified.results_io import write_shard
from paper_experiments.exp6_unified.conv_snn_exp6 import (
    LocalConvSTDPSNN, make_local_updater)
from paper_experiments.exp6_unified.mechanisms import build_spec
from paper_experiments.exp6_unified.run_unified import _make_updater
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import (
    _resolve_data_dir, NATIVE_TEMPORAL_DATASETS, _nmnist_spike_train)
from paper_experiments.exp3_bio_mechanisms.run_bio_ablation import (
    IP_TARGET_RATE)
from paper_experiments.exp7_sg.sg_models import PoissonEncoderConvT
from paper_experiments.exp8_hybrid.hybrid_models import (
    HybridConvLocal, HybridConv2Local)
from paper_experiments.exp7_sg.run_sg import (
    set_seed, _readout, build_representation, _nmnist_to_seq, _RateTap)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

EXPERIMENT  = 'exp8_hybrid'
N_FILTERS   = 64          # Local-64 front-end (the flagship extractor)
EPOCHS_SG   = 100         # head training (same as exp7)
BATCH_SIZE  = 256
LR          = 1e-3
GRAD_CLIP   = 1.0
EVAL_EVERY  = 10
KERNEL, STRIDE, PADDING = 5, 2, 2   # must match SGConvLocal / LocalConvSTDPSNN


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — train baseline Local-STDP L1, return its conv filters W [K, n_filters]
# ─────────────────────────────────────────────────────────────────────────────
def train_stdp_l1(dataset, n_filters, epochs, config, device):
    spec = build_spec(['baseline'])
    norm_target = config.weight_norm_target
    li_k = max(1, n_filters // 10)            # baseline has lateral inhibition

    model = LocalConvSTDPSNN(
        in_channels=config.in_channels, img_h=config.input_height,
        img_w=config.input_width, n_filters=n_filters,
        v_threshold=config.v_threshold_cnn, target_rate=IP_TARGET_RATE,
        eta_ip=0.0, v_th_min=0.2, v_th_max=norm_target * 1.5,
        lateral_inhibition_k=li_k, spatial_readout=False).to(device)

    updater = _make_updater(spec, model, config, k_wta=None)
    updater = make_local_updater(updater)     # per-location STDP for LocalConvSTDPSNN
    native_temporal = dataset in NATIVE_TEMPORAL_DATASETS
    encoder = PoissonEncoderT(T=config.T, scale=config.encoder_scale)
    input_dim = config.in_channels * config.input_height * config.input_width
    H, T = n_filters, config.T

    ds_kwargs = {'T': T} if native_temporal else {}
    train_set, _ = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset), **ds_kwargs)
    loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                        drop_last=True, num_workers=2, pin_memory=True)

    log.info(f'[STDP-L1 {dataset}] training {n_filters} local filters, {epochs} epochs')
    for epoch in range(epochs):
        model.train()
        for imgs, _ in loader:
            imgs = imgs.to(device); B = imgs.size(0)
            spikes_T = _nmnist_spike_train(imgs, T) if native_temporal else encoder(imgs)
            updater.init_traces(B, input_dim, H, device)
            model.reset()
            for t in range(T):
                x_t = spikes_T[t]
                s_t, _ = model(x_t)
                updater.decay_traces()
                updater.update_traces_on_spikes(x_t, s_t)
                updater.apply_stdp_batch(x_t, s_t)
            model.flush_ip()
            normalize_weights(model.W, target_norm=norm_target, dim=0, norm_type='L1')
    return model.W.detach().clone()           # [K, n_filters]


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — build SG model, load+freeze conv1 from STDP W
# ─────────────────────────────────────────────────────────────────────────────
def build_hybrid(arch, W, config, n_classes, device):
    n_filters = W.shape[1]
    if arch == 'linear':
        model = HybridConvLocal(config.in_channels, config.input_height,
                                config.input_width, n_filters=n_filters,
                                n_classes=n_classes).to(device)
        H = n_filters
    elif arch == 'conv':
        model = HybridConv2Local(config.in_channels, config.input_height,
                                 config.input_width, n1=n_filters, n2=128,
                                 n_classes=n_classes).to(device)
        H = 128
    else:
        raise ValueError(f'Unknown arch: {arch}')

    # W is [K, n_filters] with K ordered (C, kh, kw) as produced by F.unfold;
    # Conv2d weight is [n_filters, C, kh, kw] -> transpose then reshape.
    conv_w = W.t().reshape(n_filters, config.in_channels, KERNEL, KERNEL).contiguous()
    with torch.no_grad():
        model.conv1.weight.copy_(conv_w.to(device))
    model.conv1.weight.requires_grad_(False)   # FREEZE the STDP front-end
    return model, H


def _encode_conv(imgs, config, T, native_temporal):
    """imgs -> x_seq [T,B,C,H,W]. Native-temporal (N-MNIST) samples are already
    (B,T_data,C,H,W) event frames and are binarised/re-indexed to T via
    _nmnist_to_seq; static images (CIFAR/MNIST) are Poisson-encoded."""
    if native_temporal:
        return _nmnist_to_seq(imgs, T, flat=False)
    flat = PoissonEncoderT(T=T, scale=config.encoder_scale)(imgs)  # [T,B,D]
    Tn, B, _ = flat.shape
    return flat.view(Tn, B, config.in_channels, config.input_height, config.input_width)


def run_one(dataset, arch, seed, epochs_sg=EPOCHS_SG, epochs_stdp=None,
            experiment=EXPERIMENT, protocol='legacy'):
    # protocol='rev1' (revision): no best-checkpoint restore, so the reported
    # accuracies are those of the final epoch; per-layer rates are logged.
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)
    T = config.T
    native_temporal = dataset in NATIVE_TEMPORAL_DATASETS
    n_classes = 10
    input_dim = config.in_channels * config.input_height * config.input_width
    epochs_stdp = epochs_stdp or config.num_epochs_stdp
    t_start = time.time()

    # Phase 1: frozen STDP front-end
    W = train_stdp_l1(dataset, N_FILTERS, epochs_stdp, config, device)

    # Phase 2: SG head/layers on top
    model, H = build_hybrid(arch, W, config, n_classes, device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_froz  = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    log.info(f'[hybrid {dataset} {arch} s={seed}] trainable={n_train} frozen={n_froz}')

    ds_kwargs = {'T': T} if native_temporal else {}
    train_set, test_set = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset), **ds_kwargs)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs_sg)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_epoch, best_state = -1.0, -1, None
    per_epoch = []
    for epoch in range(epochs_sg):
        model.train()
        tot_loss, tot_corr, tot_n = 0.0, 0, 0
        for imgs, labs in train_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            x_seq = _encode_conv(imgs, config, T, native_temporal)
            optimizer.zero_grad()
            logits = model(x_seq)
            loss = criterion(logits, labs)
            loss.backward()
            if GRAD_CLIP > 0:
                nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optimizer.step()
            tot_loss += loss.item() * imgs.size(0)
            tot_corr += (logits.argmax(1) == labs).sum().item()
            tot_n += imgs.size(0)
        scheduler.step()

        acc = float('nan')
        if (epoch + 1) % EVAL_EVERY == 0 or epoch == epochs_sg - 1:
            model.eval(); nc, nt = 0, 0
            with torch.no_grad():
                for imgs, labs in test_loader:
                    imgs, labs = imgs.to(device), labs.to(device)
                    x_seq = _encode_conv(imgs, config, T, native_temporal)
                    nc += (model(x_seq).argmax(1) == labs).sum().item()
                    nt += imgs.size(0)
            acc = nc / nt
            if acc > best_acc:
                best_acc, best_epoch = acc, epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            log.info(f'[hybrid {dataset} {arch} s={seed}] ep {epoch+1}/{epochs_sg} '
                     f'loss={tot_loss/tot_n:.4f} train={tot_corr/tot_n:.4f} '
                     f'test_e2e={acc:.4f} best={best_acc:.4f}')
        per_epoch.append({'epoch': epoch + 1, 'train_acc': tot_corr / tot_n,
                          'test_acc_e2e': acc})

    if best_state is not None and protocol != 'rev1':
        model.load_state_dict(best_state)

    # Final e2e (+ input rate and per-layer firing rates for the SOP count)
    tap = _RateTap(model)
    model.eval(); nc, nt = 0, 0
    r_in, nb = 0.0, 0
    with torch.no_grad():
        for imgs, labs in test_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            x_seq = _encode_conv(imgs, config, T, native_temporal)
            nc += (model(x_seq).argmax(1) == labs).sum().item()
            nt += imgs.size(0)
            r_in += float(x_seq.mean()); nb += 1
    final_e2e = nc / nt
    sop_inputs = {'r_in': r_in / max(nb, 1), 'layer_rates': tap.layer_rates(), 'T': T}

    # LR readout on frozen representation (fair STDP metric).
    # NB: run_sg.build_representation uses the *flat* encoder internally and
    # reshapes to conv dims, so encoder_flat must be a real PoissonEncoderT.
    _kw = dict(is_conv=True, is_nmnist=native_temporal, T=T, in_channels=config.in_channels,
               img_h=config.input_height, img_w=config.input_width)
    enc_flat = PoissonEncoderT(T=T, scale=config.encoder_scale)
    enc_conv = PoissonEncoderConvT(T=T, scale=config.encoder_scale)
    tr_r, tr_l = build_representation(train_loader, model, enc_flat, enc_conv, device, **_kw)
    te_r, te_l = build_representation(test_loader,  model, enc_flat, enc_conv, device, **_kw)
    clf = _readout(); clf.fit(tr_r, tr_l)
    final_repr = float(clf.score(te_r, te_l))

    report = full_representation_report(tr_r, tr_l, te_r, te_l)
    report['test_accuracy'] = final_e2e
    report['test_acc_e2e']  = final_e2e
    report['test_acc_repr'] = final_repr
    report['best_accuracy'] = best_acc
    report['best_epoch']    = best_epoch
    report['sop_energy']    = synaptic_operations(te_r, fan_in=input_dim)
    report['train_time_s']  = time.time() - t_start
    report['protocol']      = protocol
    report['sop_inputs']    = sop_inputs
    report.update({
        'experiment': experiment, 'arch': f'hybrid_local{N_FILTERS}_{arch}',
        'dataset': dataset, 'seed': seed, 'n_epochs': epochs_sg,
        'n_epochs_stdp': epochs_stdp, 'hidden_size': H,
        'condition': 'hybrid', 'method': f'hybrid_{arch}',
        'frozen_frontend': 'local_stdp', 'per_epoch_stats': per_epoch,
    })
    run_id = f'hybrid_local{N_FILTERS}_{arch}_{dataset}_s{seed}'
    write_shard(experiment, run_id, report)
    log.info(f'Saved: {run_id} e2e={final_e2e:.4f} repr={final_repr:.4f} '
             f'eff_rank={report["effective_rank"]:.1f}')
    return report


def main():
    p = argparse.ArgumentParser(description='Exp8: Local-STDP + SG hybrid (NE1)')
    p.add_argument('--arch', required=True, choices=['linear', 'conv'])
    p.add_argument('--dataset', required=True, choices=['mnist', 'cifar', 'nmnist'])
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 777])
    p.add_argument('--epochs-sg', type=int, default=EPOCHS_SG)
    p.add_argument('--epochs-stdp', type=int, default=None)
    p.add_argument('--experiment', default=EXPERIMENT)
    p.add_argument('--protocol', default='legacy', choices=['legacy', 'rev1'])
    p.add_argument('--skip-existing', action='store_true')
    args = p.parse_args()
    from paper_experiments.exp6_unified.results_io import shards_dir
    for seed in args.seeds:
        if args.skip_existing and (shards_dir(args.experiment) /
                f'hybrid_local{N_FILTERS}_{args.arch}_{args.dataset}_s{seed}.json').exists():
            continue
        run_one(dataset=args.dataset, arch=args.arch, seed=seed,
                epochs_sg=args.epochs_sg, epochs_stdp=args.epochs_stdp,
                experiment=args.experiment, protocol=args.protocol)


if __name__ == '__main__':
    main()
