"""
Experiment 10 — Operating Regimes / Robustness to Hyperparameter Drift (idea #1)
================================================================================
Sweeps the LIF membrane time constant (tau) x firing threshold (V_th) for the
paper's flagship architecture pair on CIFAR-10:

    rule=stdp  -> Local-64 STDP   (LocalConvSTDPSNN, eta_ip=0 so V_th stays fixed
                                    at the swept value; tau set on the IP-LIF)
    rule=sg    -> SG conv_local_64 (SGConvLocal with parameterised ATan LIF)

One (rule, tau, V_th) point per invocation -> one shard. A SLURM array sweeps
the grid; plot_regime.py renders the accuracy heatmaps. The scientific claim:
STDP's high-accuracy operating window in (tau, V_th) space is a narrow island,
whereas SG's is a broad plateau -> neuromorphic hardware running STDP needs
adaptive (homeostatic) mechanisms.

Usage:
    python paper_experiments/exp10_operating_regime/run_regime.py \
        --rule stdp --tau 2.0 --v_threshold 0.5 --dataset cifar --seed 42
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
from models import ModelConfig, PoissonEncoderT, normalize_weights, SimpleSNN_STDP_IP
from paper_experiments.shared.metrics import synaptic_operations
from paper_experiments.exp6_unified.results_io import write_shard
from paper_experiments.exp6_unified.conv_snn_exp6 import (
    LocalConvSTDPSNN, make_local_updater)
from paper_experiments.exp6_unified.mechanisms import build_spec
from paper_experiments.exp6_unified.run_unified import (
    _make_updater, build_representation, _readout)
from paper_experiments.exp3_bio_mechanisms.run_bio_ablation import IP_TARGET_RATE
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import (
    _resolve_data_dir, NATIVE_TEMPORAL_DATASETS, _nmnist_spike_train)
from paper_experiments.exp7_sg.sg_models import SGConvLocal, SGFC
from paper_experiments.exp7_sg.run_sg import set_seed, _nmnist_to_seq
from paper_experiments.exp7_sg.run_sg import build_representation as sg_build_rep

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

EXPERIMENT  = 'exp10_regime'
N_FILTERS   = 64        # conv_local architecture
HIDDEN_FC   = 400       # fc (MLP) architecture hidden units
EPOCHS_STDP = 25        # full STDP training (matches exp6)
EPOCHS_SG   = 100       # full SG training (matches exp7) — fair accuracy axis
EPOCHS_SG_NMNIST = 40   # N-MNIST SG: T=20 makes 100 ep infeasible at grid scale
BATCH_SIZE  = 256
LR_SG       = 1e-3


def _readout_acc(model, train_loader, test_loader, encoder, T, device, H, native=False):
    tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native)
    te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H, native)
    clf = _readout(); clf.fit(tr_r, tr_l)
    acc = float(clf.score(te_r, te_l))
    fr = float(te_r.mean())
    sparsity = float((te_r == 0).mean())
    sop = float(synaptic_operations(te_r, fan_in=te_r.shape[1]))
    # total output spikes per sample (te_r is mean rate over T; sum over neurons x T)
    spike_count = float(te_r.sum(axis=1).mean() * T)
    return acc, fr, sparsity, sop, spike_count


def _loaders(dataset, config, bs, native=False):
    ds_kwargs = {'T': config.T} if native else {}
    train_set, test_set = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset),
                                       **ds_kwargs)
    tr = DataLoader(train_set, batch_size=bs, shuffle=True, drop_last=True,
                    num_workers=2, pin_memory=True)
    te = DataLoader(test_set, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)
    return tr, te


def run_stdp(arch, tau, v_threshold, dataset, seed, config, device, epochs):
    spec = build_spec(['baseline'])
    T = config.T
    input_dim = config.in_channels * config.input_height * config.input_width
    norm_target = config.weight_norm_target

    if arch == 'conv_local':
        H = N_FILTERS
        model = LocalConvSTDPSNN(
            in_channels=config.in_channels, img_h=config.input_height,
            img_w=config.input_width, n_filters=H, v_threshold=v_threshold,
            target_rate=IP_TARGET_RATE, eta_ip=0.0, v_th_min=0.2,
            v_th_max=norm_target * 1.5, lateral_inhibition_k=max(1, H // 10),
            spatial_readout=False).to(device)
        model.lif.tau = float(tau)
        updater = make_local_updater(_make_updater(spec, model, config, k_wta=None))
    elif arch == 'fc':
        H = HIDDEN_FC
        model = SimpleSNN_STDP_IP(
            input_dim=input_dim, hidden_size=H, v_threshold=v_threshold,
            target_rate=IP_TARGET_RATE, eta_ip=0.0, v_th_min=0.2,
            v_th_max=norm_target * 1.5, lateral_inhibition_k=max(1, H // 10)).to(device)
        model.lif.tau = float(tau)
        updater = _make_updater(spec, model, config, k_wta=max(1, H // 10))
    else:
        raise ValueError(arch)

    native = dataset in NATIVE_TEMPORAL_DATASETS
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)
    train_loader, test_loader = _loaders(dataset, config, config.batch_size, native)
    for _ in range(epochs):
        model.train()
        for imgs, _l in train_loader:
            imgs = imgs.to(device); B = imgs.size(0)
            spikes_T = _nmnist_spike_train(imgs, T) if native else encoder(imgs)
            updater.init_traces(B, input_dim, H, device); model.reset()
            for t in range(T):
                x_t = spikes_T[t]; s_t, _ = model(x_t)
                updater.decay_traces(); updater.update_traces_on_spikes(x_t, s_t)
                updater.apply_stdp_batch(x_t, s_t)
            model.flush_ip()
            normalize_weights(model.W, target_norm=norm_target, dim=0, norm_type='L1')
    return _readout_acc(model, train_loader, test_loader, encoder, T, device, H, native)


def run_sg(arch, tau, v_threshold, dataset, seed, config, device, epochs):
    T = config.T
    input_dim = config.in_channels * config.input_height * config.input_width
    is_conv = (arch == 'conv_local')
    if arch == 'conv_local':
        model = SGConvLocal(config.in_channels, config.input_height, config.input_width,
                            n_filters=N_FILTERS, n_classes=10,
                            lif_tau=float(tau), lif_vth=float(v_threshold)).to(device)
    elif arch == 'fc':
        model = SGFC(input_dim=input_dim, hidden=HIDDEN_FC, n_classes=10,
                     lif_tau=float(tau), lif_vth=float(v_threshold)).to(device)
    else:
        raise ValueError(arch)

    native = dataset in NATIVE_TEMPORAL_DATASETS
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)

    def shape(imgs):
        if native:                                          # N-MNIST: native frames
            return _nmnist_to_seq(imgs, T, flat=not is_conv)
        x = encoder(imgs)                                   # [T, B, D]
        if is_conv:
            x = x.view(T, imgs.size(0), config.in_channels,
                       config.input_height, config.input_width)
        return x

    train_loader, test_loader = _loaders(dataset, config, BATCH_SIZE, native)
    opt = torch.optim.Adam(model.parameters(), lr=LR_SG)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for imgs, labs in train_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            opt.zero_grad()
            loss = crit(model(shape(imgs)), labs)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval(); nc, nt = 0, 0
    with torch.no_grad():
        for imgs, labs in test_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            nc += (model(shape(imgs)).argmax(1) == labs).sum().item(); nt += imgs.size(0)
    e2e = nc / nt
    _kw = dict(is_conv=is_conv, is_nmnist=native, T=T, in_channels=config.in_channels,
               img_h=config.input_height, img_w=config.input_width)
    te_r, _ = sg_build_rep(test_loader, model, encoder, None, device, **_kw)
    fr = float(te_r.mean())
    sparsity = float((te_r == 0).mean())
    sop = float(synaptic_operations(te_r, fan_in=te_r.shape[1]))
    spike_count = float(te_r.sum(axis=1).mean() * T)
    return e2e, fr, sparsity, sop, spike_count


def run_one(rule, tau, v_threshold, dataset, seed, arch='conv_local',
            epochs=None, experiment=EXPERIMENT):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)
    t0 = time.time()
    if rule == 'stdp':
        ep = epochs or EPOCHS_STDP
        acc, fr, sparsity, sop, spk = run_stdp(arch, tau, v_threshold, dataset, seed, config, device, ep)
    elif rule == 'sg':
        default_sg = EPOCHS_SG_NMNIST if dataset in NATIVE_TEMPORAL_DATASETS else EPOCHS_SG
        ep = epochs or default_sg
        acc, fr, sparsity, sop, spk = run_sg(arch, tau, v_threshold, dataset, seed, config, device, ep)
    else:
        raise ValueError(rule)
    report = {
        'experiment': experiment, 'rule': rule, 'arch': arch, 'tau': float(tau),
        'v_threshold': float(v_threshold), 'dataset': dataset, 'seed': seed,
        'n_epochs': ep, 'accuracy': acc, 'fr_mean': fr, 'sparsity': sparsity,
        'sop_energy': sop, 'spike_count': spk, 'train_time_s': time.time() - t0,
    }
    run_id = f'regime_{rule}_{arch}_tau{tau:g}_vth{v_threshold:g}_{dataset}_s{seed}'
    write_shard(experiment, run_id, report)
    log.info(f'Saved {run_id}: acc={acc:.4f} fr={fr:.4f} spikes={spk:.1f}')
    return report


def main():
    p = argparse.ArgumentParser(description='Exp10: operating-regime sweep (NE/idea1)')
    p.add_argument('--rule', required=True, choices=['stdp', 'sg'])
    p.add_argument('--arch', default='conv_local', choices=['conv_local', 'fc'])
    p.add_argument('--tau', type=float, required=True)
    p.add_argument('--v_threshold', type=float, required=True)
    p.add_argument('--dataset', default='cifar', choices=['cifar', 'mnist', 'nmnist'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--experiment', default=EXPERIMENT)
    args = p.parse_args()
    run_one(args.rule, args.tau, args.v_threshold, args.dataset, args.seed,
            arch=args.arch, epochs=args.epochs, experiment=args.experiment)


if __name__ == '__main__':
    main()
