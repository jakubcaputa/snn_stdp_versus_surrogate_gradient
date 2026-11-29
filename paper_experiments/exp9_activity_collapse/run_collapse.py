"""
Experiment 9 — Activity Collapse (idea #5)
==========================================
Demonstrates the historical failure mode that motivated Local STDP: classic /
unstabilised STDP on CIFAR-10 drives the network to *activity collapse* (firing
rate -> 0, neurons go dead), whereas the stabilised + per-location (Local) rule
sustains a healthy firing regime.

The collapse is a FIRING-RATE phenomenon, not an accuracy one, so the primary
signal logged here is per-epoch mean firing rate and dead-neuron fraction
(accuracy via LR readout is logged secondarily at eval epochs). This stays
clean even on CIFAR where absolute accuracy is modest.

Conditions (one architecture family per run):
  arch=conv        -> SmallConvSTDPSNN   (global STDP, spatially-averaged patch)
  arch=conv_local  -> LocalConvSTDPSNN   (per-location STDP)
  condition=naive    -> stabilisers removed (expect collapse)
  condition=baseline -> full stabiliser stack (expect sustained activity)

Usage:
    python paper_experiments/exp9_activity_collapse/run_collapse.py \
        --arch conv --condition naive --dataset cifar --seed 42
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))

from datasets import get_datasets
from models import (ModelConfig, PoissonEncoderT, normalize_weights,
                    normalize_weights as _nw)
from paper_experiments.exp6_unified.results_io import write_shard
from paper_experiments.exp6_unified.conv_snn_exp6 import (
    SmallConvSTDPSNN, LocalConvSTDPSNN, make_local_updater)
from paper_experiments.exp6_unified.mechanisms import build_spec
from paper_experiments.exp6_unified.run_unified import (
    _make_updater, build_representation, _readout)
from paper_experiments.exp3_bio_mechanisms.run_bio_ablation import (
    IP_TARGET_RATE, IP_LR_ACTIVE, normalize_weights_l2)
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import (
    _resolve_data_dir, NATIVE_TEMPORAL_DATASETS)
from paper_experiments.exp7_sg.run_sg import set_seed

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

EXPERIMENT = 'exp9_collapse'
N_FILTERS  = 64
EPOCHS     = 25          # collapse appears early; 25 epochs is plenty
EVAL_EVERY = 5
DEAD_THR   = 1e-3        # neuron is "dead" if mean firing rate < this


def build_model_updater(arch, condition, config, device):
    spec = build_spec([condition])
    nf = N_FILTERS
    eta_ip = IP_LR_ACTIVE if spec.intrinsic_plasticity else 0.0
    norm_target = config.weight_norm_target
    li_k = max(1, nf // 10) if spec.lateral_inhibition else None
    common = dict(in_channels=config.in_channels, img_h=config.input_height,
                  img_w=config.input_width, n_filters=nf,
                  v_threshold=config.v_threshold_cnn, target_rate=IP_TARGET_RATE,
                  eta_ip=eta_ip, v_th_min=0.2, v_th_max=norm_target * 1.5,
                  lateral_inhibition_k=li_k)
    if arch == 'conv':
        model = SmallConvSTDPSNN(**common).to(device)
        k_wta = (max(1, nf // 10) if spec.wta else None)
        updater = _make_updater(spec, model, config, k_wta)
    elif arch == 'conv_local':
        model = LocalConvSTDPSNN(spatial_readout=False, **common).to(device)
        updater = _make_updater(spec, model, config, k_wta=None)
        updater = make_local_updater(updater)   # per-location STDP
    else:
        raise ValueError(arch)
    return model, updater, spec


def run_one(arch, condition, dataset, seed, epochs=EPOCHS, experiment=EXPERIMENT):
    if dataset in NATIVE_TEMPORAL_DATASETS:
        raise NotImplementedError('exp9 pilot supports frame datasets (cifar, mnist).')
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)
    T = config.T
    H = N_FILTERS
    input_dim = config.in_channels * config.input_height * config.input_width
    norm_target = config.weight_norm_target

    model, updater, spec = build_model_updater(arch, condition, config, device)
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)

    train_set, test_set = get_datasets(dataset=dataset, data_dir=_resolve_data_dir(dataset))
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                              drop_last=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=config.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    log.info(f'[collapse {arch}/{condition} {dataset} s={seed}] '
             f'li={spec.lateral_inhibition} wta={spec.wta} norm={spec.norm_type} '
             f'rule={getattr(spec, "rule", None)}')

    traj = []   # per-epoch: firing rate, dead fraction, (accuracy at eval epochs)
    t_start = time.time()
    for epoch in range(epochs):
        model.train()
        epoch_fr = []
        for imgs, _ in train_loader:
            imgs = imgs.to(device); B = imgs.size(0)
            spikes_T = encoder(imgs)
            updater.init_traces(B, input_dim, H, device)
            model.reset()
            cum_s = torch.zeros(B, H, device=device)
            for t in range(T):
                x_t = spikes_T[t]
                s_t, _ = model(x_t)
                cum_s += s_t
                updater.decay_traces()
                updater.update_traces_on_spikes(x_t, s_t)
                updater.apply_stdp_batch(x_t, s_t)
            model.flush_ip()
            # weight normalisation (skipped when norm_type == 'none', e.g. naive)
            if spec.norm_type == 'L2':
                normalize_weights_l2(model.W, target_norm=norm_target, dim=0)
            elif spec.norm_type == 'L1':
                normalize_weights(model.W, target_norm=norm_target, dim=0, norm_type='L1')
            epoch_fr.append((cum_s.sum(0) / (B * T)).detach().cpu())

        avg_fr = torch.stack(epoch_fr).mean(0).numpy()      # per-neuron mean rate
        fr_mean = float(avg_fr.mean())
        dead_frac = float((avg_fr < DEAD_THR).mean())

        acc = float('nan')
        if (epoch + 1) % EVAL_EVERY == 0 or epoch == epochs - 1:
            tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, False)
            te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H, False)
            clf = _readout(); clf.fit(tr_r, tr_l)
            acc = float(clf.score(te_r, te_l))
        traj.append({'epoch': epoch + 1, 'fr_mean': fr_mean,
                     'dead_frac': dead_frac, 'acc': acc})
        log.info(f'[collapse {arch}/{condition} s={seed}] ep {epoch+1}/{epochs} '
                 f'fr={fr_mean:.4f} dead={dead_frac:.3f} acc={acc}')

    report = {
        'experiment': experiment, 'arch': arch, 'condition': condition,
        'dataset': dataset, 'seed': seed, 'n_epochs': epochs,
        'hidden_size': H, 'method': f'{arch}_{condition}',
        'fr_trajectory':   [r['fr_mean']  for r in traj],
        'dead_trajectory': [r['dead_frac'] for r in traj],
        'acc_trajectory':  [r['acc']      for r in traj],
        'final_fr_mean':   traj[-1]['fr_mean'],
        'final_dead_frac': traj[-1]['dead_frac'],
        'final_acc':       traj[-1]['acc'],
        'train_time_s':    time.time() - t_start,
        'per_epoch_stats': traj,
    }
    run_id = f'collapse_{arch}_{condition}_{dataset}_s{seed}'
    write_shard(experiment, run_id, report)
    log.info(f'Saved: {run_id} final_fr={report["final_fr_mean"]:.4f} '
             f'dead={report["final_dead_frac"]:.3f} acc={report["final_acc"]}')
    return report


def main():
    p = argparse.ArgumentParser(description='Exp9: activity collapse (NE5)')
    p.add_argument('--arch', required=True, choices=['conv', 'conv_local'])
    p.add_argument('--condition', required=True,
                   choices=['baseline', 'naive', 'nonorm', 'noli'])
    p.add_argument('--dataset', default='cifar', choices=['cifar', 'mnist'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--experiment', default=EXPERIMENT)
    args = p.parse_args()
    run_one(args.arch, args.condition, args.dataset, args.seed,
            epochs=args.epochs, experiment=args.experiment)


if __name__ == '__main__':
    main()
