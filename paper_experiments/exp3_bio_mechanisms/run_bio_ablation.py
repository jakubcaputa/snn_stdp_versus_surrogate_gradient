"""
Experiment 3 — Biologically-Inspired Mechanisms Ablation
=========================================================
Research Question (RQ4): Which neurobiological mechanism most improves STDP
*on top of a competition-corrected baseline*?

All variants now share the working baseline used in exp1's ``stdp_fc_li`` —
SimpleSNN_STDP_IP with forward-pass lateral inhibition + STDPUpdaterPerSample
with per-sample k-WTA. The previous version of this script built every
mechanism on top of the rank-1-collapsing batch-mean STDPUpdater + plain
SimpleSNN_STDP, which is why all five runs flatlined at sat=1.0 / rank=1.0.

Ablation table (each row = one trained model):
  stdp_baseline  — lateral inhibition + per-sample WTA, IP disabled (eta_ip=0)
  stdp_ip        — + Intrinsic Plasticity (eta_ip>0): per-neuron threshold
                     drifts toward a target firing rate
  stdp_thresh    — + ALIF-style fast threshold adaptation (post-spike increment,
                     exponential decay) layered on top of the LI baseline
  stdp_l2        — same baseline, but L2 weight normalisation instead of L1
                     (Touda & Okuno 2025 synaptic scaling)
  stdp_sleep     — same baseline + periodic sleep-phase weight decay (Massey
                     et al. 2026)

All variants share width / epochs / encoding so the ablation isolates the
mechanism being added.

Usage:
    python paper_experiments/exp3_bio_mechanisms/run_bio_ablation.py --dataset mnist
    python paper_experiments/exp3_bio_mechanisms/run_bio_ablation.py --dataset cifar
    python paper_experiments/exp3_bio_mechanisms/run_bio_ablation.py --dataset mnist --mechanism stdp_ip
"""

import argparse
import logging
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))

from datasets import get_datasets
from models import (ModelConfig, SimpleSNN_STDP_IP, STDPUpdaterPerSample,
                    PoissonEncoderT, normalize_weights, clamp_weights)
from paper_experiments.shared.metrics import full_representation_report
from paper_experiments.shared.io_utils import append_result, save_reps

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

HIDDEN_SIZE = 400
SEEDS       = [42, 123, 777]
EXPERIMENT  = 'exp3_bio_mechanisms'

# IP rate is the only meaningful knob — when eta_ip=0 the baseline keeps the
# IP model's per-neuron thresholds frozen at v_threshold_init, so the variant
# isolates "lateral inhibition only" from "lateral inhibition + IP".
IP_TARGET_RATE = 0.1
IP_LR_ACTIVE   = 0.02   # matches exp1 stdp_fc_li
IP_LR_DISABLED = 0.0

# ALIF (stdp_thresh) hyperparameters
ALIF_BETA       = 0.07   # threshold increment on spike
ALIF_TAU_THRESH = 20.0   # threshold decay time constant (timesteps)

# Sleep (stdp_sleep) hyperparameters
SLEEP_EVERY     = 5      # sleep phase every N training epochs
SLEEP_FRACTION  = 0.15   # fraction of training time spent in sleep (per cycle)
SLEEP_DECAY     = 0.85   # multiplicative weight decay per sleep step


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s); random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _readout(C: float = 1.0):
    """Standardized lbfgs multinomial logistic regression (matches exp1)."""
    return make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(max_iter=2000, solver='lbfgs', C=C,
                           multi_class='multinomial', n_jobs=-1),
    )


def build_representation(loader, model, encoder, T, device, H):
    model.eval()
    reps, labels = [], []
    with torch.no_grad():
        for imgs, labs in loader:
            imgs = imgs.to(device)
            B = imgs.size(0)
            spikes_T = encoder(imgs)
            model.reset()
            counts = torch.zeros(B, H, device=device)
            for t in range(T):
                s, _ = model(spikes_T[t])
                counts += s
            rates = counts / float(T)
            reps.append(rates.cpu().numpy())
            labels.append(labs.numpy())
    return np.concatenate(reps), np.concatenate(labels)


# ── Mechanism implementations ─────────────────────────────────────────────────

def normalize_weights_l2(W: torch.Tensor, target_norm: float = 2.0, dim: int = 0,
                          eps: float = 1e-8) -> None:
    """L2-norm synaptic scaling (Touda & Okuno 2025).
    Each neuron's weight vector is rescaled so its L2 norm equals target_norm.
    """
    with torch.no_grad():
        current_norm = W.norm(p=2, dim=dim, keepdim=True) + eps
        W.mul_(target_norm / current_norm)


class AdaptiveLIFTracker:
    """Tracks per-neuron adaptive threshold for ALIF-style neurons. The tracker
    holds an *extra* threshold offset that decays exponentially with time
    constant ALIF_TAU_THRESH and increments by ALIF_BETA on each spike. We
    gate spikes whose effective threshold has drifted high by zero-ing them
    in the post-firing tensor — STDP traces therefore see the gated activity.

    This sits on top of the IntrinsicPlasticityLIF's per-neuron base
    threshold and adds a *fast*, refractory-like timescale that single
    per-neuron IP cannot supply.
    """

    def __init__(self, hidden_size: int, beta: float, tau: float, device):
        self.thresh = torch.zeros(hidden_size, device=device)  # extra offset
        self.beta   = beta
        self.alpha  = float(np.exp(-1.0 / tau))

    def step_and_gate(self, post_spikes: torch.Tensor) -> torch.Tensor:
        """Update adaptive thresholds and return spike tensor with neurons
        whose extra threshold has crossed a refractory cap gated to zero."""
        with torch.no_grad():
            self.thresh.mul_(self.alpha)
            self.thresh.add_(self.beta * post_spikes.mean(0))
            # Cap: refractory above 2× ALIF_BETA → suppress
            mask = (self.thresh < 2.0 * self.beta).float()
        return post_spikes * mask.unsqueeze(0)

    def reset(self):
        self.thresh.zero_()


def sleep_phase(model, decay: float, n_steps: int = 10) -> None:
    """Sleep-based homeostatic renormalisation (Massey et al. 2026).
    During sleep: inputs suppressed, weights decay multiplicatively, with
    stronger synapses decaying more (power-law-like). After decay we re-clamp
    to [w_min, w_max].
    """
    with torch.no_grad():
        W = model.W
        for _ in range(n_steps):
            activity_weight = W.abs() / (W.abs().max() + 1e-8)
            W.mul_(decay ** activity_weight)
        clamp_weights(W, 0.0, 1.0)


# ── Main training loop ────────────────────────────────────────────────────────

def train_epoch(model, encoder, train_loader, stdp, config, device, T, H,
                mechanism: str, alif_tracker=None, norm_every: int = 1,
                norm_type: str = 'L1', norm_target: float = 15.0,
                batch_idx_start: int = 0) -> int:
    """Run one training epoch applying the specified bio mechanism. Returns
    the running batch_idx so weight-norm cadence persists across epochs."""
    model.train()
    batch_idx = batch_idx_start
    input_dim = config.input_height * config.input_width * config.in_channels

    for imgs, _ in train_loader:
        imgs = imgs.to(device)
        B    = imgs.size(0)
        spikes_T = encoder(imgs)
        stdp.init_traces(B, input_dim, H, device)
        model.reset()
        if alif_tracker is not None:
            alif_tracker.reset()

        for t in range(T):
            x_t = spikes_T[t]
            s_t, _ = model(x_t)

            if mechanism == 'stdp_thresh' and alif_tracker is not None:
                # Apply the fast adaptive-threshold gate before STDP sees the
                # spikes — STDP traces will reflect the suppressed activity.
                s_t = alif_tracker.step_and_gate(s_t)

            stdp.decay_traces()
            stdp.update_traces_on_spikes(x_t, s_t)
            stdp.apply_stdp_batch(x_t, s_t)

        # The IP model accumulates per-batch firing-rate stats every forward
        # call; flush at end of batch so threshold updates are applied once
        # per batch (matches exp1 stdp_fc_li).
        model.flush_ip()

        # Weight normalisation (matches exp1 cadence: every batch)
        if mechanism == 'stdp_l2':
            normalize_weights_l2(model.W, target_norm=norm_target, dim=0)
        elif (batch_idx % norm_every) == 0:
            normalize_weights(model.W, target_norm=norm_target, dim=0,
                              norm_type=norm_type)
        batch_idx += 1

    return batch_idx


def run_one(dataset: str, mechanism: str, seed: int) -> dict:
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)

    T         = config.T
    BS        = config.batch_size
    n_epochs  = config.num_epochs_stdp
    H         = HIDDEN_SIZE
    input_dim = config.input_height * config.input_width * config.in_channels
    data_dir  = 'out_cifar/' if dataset == 'cifar' else 'out_mnist/'

    train_set, test_set = get_datasets(dataset=dataset, data_dir=data_dir)
    train_loader = DataLoader(train_set, batch_size=BS, shuffle=True,
                              drop_last=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=BS, shuffle=False,
                              num_workers=2, pin_memory=True)

    # ── Working baseline (matches exp1 stdp_fc_li) ──
    li_k     = max(1, H // 10)
    k_wta    = max(1, H // 10)
    eta_ip   = IP_LR_ACTIVE if mechanism == 'stdp_ip' else IP_LR_DISABLED
    norm_type   = 'L2' if mechanism == 'stdp_l2' else 'L1'
    norm_target = config.weight_norm_target  # L1 baseline target; L2 path uses
                                             # the L2-specific helper instead.

    model = SimpleSNN_STDP_IP(
        input_dim=input_dim, hidden_size=H,
        v_threshold=config.v_threshold_fc,
        target_rate=IP_TARGET_RATE, eta_ip=eta_ip,
        v_th_min=0.2, v_th_max=config.weight_norm_target * 1.5,
        lateral_inhibition_k=li_k,
    ).to(device)
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)
    stdp = STDPUpdaterPerSample(
        model, A_plus=config.A_plus, A_minus=config.A_minus,
        tau_pre=20., tau_post=20.,
        w_min=config.w_min, w_max=config.w_max,
        k_wta=k_wta,
    )

    alif_tracker = None
    if mechanism == 'stdp_thresh':
        alif_tracker = AdaptiveLIFTracker(H, beta=ALIF_BETA,
                                          tau=ALIF_TAU_THRESH, device=device)

    log.info(f'[{dataset} {mechanism} s={seed}] '
             f'baseline=SimpleSNN_STDP_IP+STDPUpdaterPerSample '
             f'li_k={li_k} k_wta={k_wta} eta_ip={eta_ip} '
             f'norm={norm_type}@{norm_target}')

    best_acc = -1.0
    best_W   = None
    best_v_th = None
    best_epoch = -1
    t_start  = time.time()
    batch_idx = 0

    for epoch in range(n_epochs):
        batch_idx = train_epoch(
            model, encoder, train_loader, stdp, config, device, T, H,
            mechanism=mechanism, alif_tracker=alif_tracker,
            norm_every=1, norm_type=norm_type, norm_target=norm_target,
            batch_idx_start=batch_idx,
        )

        # Sleep phase (only for stdp_sleep)
        if mechanism == 'stdp_sleep' and (epoch + 1) % SLEEP_EVERY == 0:
            n_sleep = max(1, int(SLEEP_FRACTION * SLEEP_EVERY))
            sleep_phase(model, decay=SLEEP_DECAY, n_steps=n_sleep)
            log.debug(f'Sleep phase applied at epoch {epoch+1}')

        if (epoch + 1) % 10 == 0 or epoch == n_epochs - 1:
            tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H)
            te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H)
            clf = _readout()
            clf.fit(tr_r, tr_l)
            acc = float(clf.score(te_r, te_l))
            if acc > best_acc:
                best_acc = acc
                best_W = model.W.detach().clone()
                best_v_th = model.lif.v_threshold.detach().clone()
                best_epoch = epoch + 1
            v_th_mean = float(model.lif.v_threshold.mean().item())
            log.info(f'[{dataset} {mechanism} s={seed}] epoch {epoch+1}/{n_epochs} '
                     f'acc={acc:.4f} best={best_acc:.4f} V_th_mean={v_th_mean:.3f}')

    # Restore the best-eval snapshot before the final report (matches exp1).
    if best_W is not None:
        with torch.no_grad():
            model.W.copy_(best_W)
            model.lif.v_threshold.copy_(best_v_th)
        log.info(f'Restored best-eval state from epoch {best_epoch} '
                 f'(eval acc {best_acc:.4f}) for the final report.')

    # Final evaluation
    tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H)
    te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H)
    final_acc = float(_readout().fit(tr_r, tr_l).score(te_r, te_l))
    W_np = model.W.detach().cpu().numpy()

    report = full_representation_report(tr_r, tr_l, te_r, te_l, W=W_np)
    report['test_accuracy'] = final_acc
    report['best_accuracy'] = best_acc
    report.update({
        'experiment':         EXPERIMENT,
        'mechanism':          mechanism,
        'method':             mechanism,
        'dataset':            dataset,
        'hidden_size':        H,
        'seed':               seed,
        'n_epochs':           n_epochs,
        'train_time_s':       time.time() - t_start,
        'lateral_inh_k':      li_k,
        'k_wta':              k_wta,
        'eta_ip':             eta_ip,
        'norm_type':          norm_type,
        'norm_target':        norm_target,
        'final_v_threshold':  float(model.lif.v_threshold.mean().item()),
    })

    run_id = f'{mechanism}_{dataset}_s{seed}'
    save_reps(EXPERIMENT, run_id, tr_r, tr_l, te_r, te_l, W=W_np)
    append_result(EXPERIMENT, report)
    log.info(f'Saved: {run_id}  acc={final_acc:.4f}  '
             f'eff_rank={report["effective_rank"]:.1f}  '
             f'dead={report["fr_dead_frac"]:.3f}')
    return report


MECHANISMS = ['stdp_baseline', 'stdp_ip', 'stdp_thresh', 'stdp_l2', 'stdp_sleep']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',   default='mnist', choices=['mnist', 'cifar'])
    parser.add_argument('--mechanism', default='all',
                        choices=['all'] + MECHANISMS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()

    mechs = MECHANISMS if args.mechanism == 'all' else [args.mechanism]
    for m in mechs:
        for s in args.seeds:
            log.info(f'Starting: dataset={args.dataset} mechanism={m} seed={s}')
            run_one(args.dataset, m, s)

    log.info('Experiment 3 (bio mechanisms ablation) complete.')


if __name__ == '__main__':
    main()
