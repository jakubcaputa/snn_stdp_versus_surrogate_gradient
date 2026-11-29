"""
Experiment 6 — Unified STDP Mechanism Benchmark (runner)
=========================================================
Merges and upgrades exp2 (R-STDP / three-factor) and exp3 (bio mechanisms) into
a single factorial study on one shared, competition-corrected substrate. Every
condition is a *set* of mechanisms (see mechanisms.py); single mechanisms and
combinations run through the same loop.

Upgrades over exp2/exp3:
  * multi-seed by default (mean ± CI in the analysis), not n=1;
  * arbitrary mechanism *combinations* (interaction study), not one-at-a-time;
  * weight matrices + SOP energy proxy saved for the weight-distribution and
    Pareto analyses;
  * one reference SG-MLP upper bound is read from exp1 by the analyzer.

Usage:
    # Single-mechanism calibration sweep on MNIST, 5 seeds
    python paper_experiments/exp6_unified/run_unified.py --dataset mnist \
        --plan single --seeds 42 123 777 1000 2025

    # 2^3 factorial (thresh x l2 x rstdp)
    python paper_experiments/exp6_unified/run_unified.py --dataset mnist --plan factorial

    # One explicit combination
    python paper_experiments/exp6_unified/run_unified.py --dataset mnist \
        --conditions thresh+rstdp l2+rstdp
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
                    STDPUpdater, PoissonEncoderT, normalize_weights,
                    IntrinsicPlasticityLIF)
from paper_experiments.shared.metrics import (full_representation_report,
                                              synaptic_operations)
from paper_experiments.shared.io_utils import save_reps
from paper_experiments.exp6_unified.results_io import write_shard
from paper_experiments.exp6_unified.conv_snn_exp6 import (
    SmallConvSTDPSNN, DeepConvSTDPSNN, make_deep_updater,
    LocalConvSTDPSNN, make_local_updater,
    DeepLocalFCSNN, LocalConv2SNN, LocalConv2FCSNN, MultiLayerSTDPUpdater)

# Reuse verified helpers from exp2 / exp3.
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import (
    STDPUpdaterPerSample3F, _per_sample_reward, _nmnist_spike_train,
    _resolve_data_dir, NATIVE_TEMPORAL_DATASETS)
from paper_experiments.exp3_bio_mechanisms.run_bio_ablation import (
    AdaptiveLIFTracker, sleep_phase, normalize_weights_l2,
    ALIF_BETA, ALIF_TAU_THRESH, SLEEP_EVERY, SLEEP_FRACTION, SLEEP_DECAY,
    IP_TARGET_RATE, IP_LR_ACTIVE)

from paper_experiments.exp6_unified.mechanisms import (
    MechanismSpec, build_spec, condition_name, arm_of,
    STDPUpdaterAdditive, STDPUpdaterTriplet, STDPUpdaterBCM,
    heterosynaptic_normalize, regrow_dead_neurons,
    SINGLE_CONDITIONS, SUBTRACTIVE_CONDITIONS, ADDITIVE_CONDITIONS,
    factorial_conditions, all_conditions)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

HIDDEN_SIZE    = 400
CNN_N_FILTERS  = 64
CNN_LOCAL_128  = 128   # Local-128 scaling variant
CNN_LOCAL_256  = 256   # Local-256 scaling variant
CNN2_N1        = 128   # L1 filters (conv)
CNN2_N2        = 256   # L2 neurons (FC)

# Multi-layer local STDP study (Priority 4)
# 7 configurations: {2L-fc-s, 2L-fc-m} × {sim, seq} + {2L-conv} × {sim, seq} + 3L-seq
ML_N1_S  = 64    # small L1
ML_N1_M  = 128   # medium L1
ML_N2_FC = 256   # FC hidden layer (L2 for 2L-fc, L3 for 3L)
ML_N2_CV = 128   # LocalConv L2 filters (2L-conv, 3L)
# Wide 2L-conv variant (depth-ceiling-at-capacity test, R5 reviewer follow-up):
# both layers sized to the capacity at which the helpful mechanisms (e.g.
# heterosynaptic competition) cross from harmful to beneficial (>=256 filters).
ML_N1_W  = 128   # wide L1
ML_N2_W  = 256   # wide LocalConv L2 filters
# Sequential split fractions (of total epochs)
ML_SEQ_SPLIT2  = 0.60   # 2L: 60% L1, 40% L2
ML_SEQ_SPLIT3A = 0.40   # 3L: 40% L1 ...
ML_SEQ_SPLIT3B = 0.80   #            ... 40% L2, 20% L3

_MULTILAYER_ARCHS = frozenset({
    'local2_fc_s_sim', 'local2_fc_s_seq',
    'local2_fc_m_sim', 'local2_fc_m_seq',
    'local2_conv_sim', 'local2_conv_seq',
    'local2_conv_w_sim', 'local2_conv_w_seq',
    'local3_seq',
})
# Every architecture built from LocalConvSTDPSNN. The two *_avgupd / *_wta tags
# are the decomposition controls for the local-vs-global comparison; the first
# four are the published configurations and keep their original behaviour.
_LOCAL_CONV_ARCHS = frozenset({
    'conv_local', 'conv_local_sp', 'conv_local_128', 'conv_local_256',
    'conv_local_avgupd', 'conv_local_wta',
})
SEEDS       = [42, 123, 777, 1000, 2025]
EXPERIMENT  = 'exp6_unified'
EVAL_EVERY  = 5
STRUCTURAL_EVERY = 5        # regrow dead neurons every N epochs
HETERO_GAMMA     = 0.25     # fraction of column mean subtracted per batch (hetero)


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s); random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _readout(C: float = 1.0):
    return make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(max_iter=2000, solver='lbfgs', C=C,
                           multi_class='multinomial', n_jobs=-1))


# R-STDP refreshes its snapshot classifier on this fixed schedule. Kept separate
# from the evaluation cadence so that --eval-every never changes the rule.
SNAPSHOT_EVERY = 5


def _val_score(tr_r, tr_l, seed: int) -> float:
    """Validation accuracy without touching the test set: fit the readout on
    90% of the training representations and score the held-out 10%. The split
    depends only on the seed, so it is the same at every checkpoint."""
    idx = np.random.RandomState(seed).permutation(len(tr_l))
    n_val = len(idx) // 10
    va, tr = idx[:n_val], idx[n_val:]
    return float(_readout().fit(tr_r[tr], tr_l[tr]).score(tr_r[va], tr_l[va]))


def _reward_control(reward: torch.Tensor, mode: str, flip_p: float) -> torch.Tensor:
    """Reward-signal controls for R-STDP (revision, reviewers 2.2 / 3.6 / 4.3).

    normal  - reward as computed (published behaviour)
    shuffle - rewards permuted across the samples of the minibatch: the reward
              *rate* is unchanged, its relation to the sample is destroyed
    ones    - every sample rewarded: the R-STDP update form with no reward
              information at all
    flip    - each sample's outcome inverted with probability flip_p
    A reward of exactly zero for the whole batch means "no snapshot classifier
    yet" and is left untouched, so the warm-up phase is identical in all modes.
    """
    if mode == 'normal' or not bool((reward != 0).any()):
        return reward
    if mode == 'shuffle':
        return reward[torch.randperm(reward.shape[0], device=reward.device)]
    if mode == 'ones':
        return torch.ones_like(reward)
    if mode == 'flip':
        flip = torch.rand_like(reward) < flip_p
        signed = bool((reward < 0).any())            # {-1,+1} variant
        flipped = -reward if signed else 1.0 - reward
        return torch.where(flip, flipped, reward)
    raise ValueError(mode)


def _update_snr(deltas: list) -> dict:
    """Signal-to-noise ratio of the weight update across minibatches.

    deltas: K flattened per-minibatch weight changes dW_k. The signal is the
    component they share (their mean); the noise is what differs between
    minibatches:  SNR = ||mean_k dW_k|| / sqrt(mean_k ||dW_k - mean||^2).
    Also returns the mean pairwise cosine between minibatch updates, a
    scale-free version of the same quantity.
    """
    D = torch.stack(deltas).double()                 # [K, P]
    mu = D.mean(0)
    noise = (D - mu).pow(2).sum(1).mean().sqrt()
    Dn = D / D.norm(dim=1, keepdim=True).clamp_min(1e-30)
    C = Dn @ Dn.t()
    K = D.shape[0]
    cos = (C.sum() - C.diag().sum()) / (K * (K - 1))
    return {'snr': float(mu.norm() / noise.clamp_min(1e-30)),
            'cos': float(cos), 'norm': float(D.norm(dim=1).mean())}


def layer_rates(loader, model, encoder, T, device, native_temporal=False,
                max_batches: int = 8) -> dict:
    """Per-layer firing rates and the input spike rate on (part of) a loader,
    plus the layer geometry - everything needed to count synaptic operations
    per layer afterwards (revision, reviewer 3.3)."""
    acc = {}
    hooks = []

    def _mk(name):
        def _hook(_m, _inp, out):
            a = acc.setdefault(name, [0.0, 0])
            a[0] += float(out.mean()); a[1] += 1
        return _hook
    for name, mod in model.named_modules():
        if isinstance(mod, IntrinsicPlasticityLIF):
            hooks.append(mod.register_forward_hook(_mk(name)))
    r_in, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i, (imgs, _) in enumerate(loader):
            if i >= max_batches:
                break
            imgs = imgs.to(device)
            spikes_T = _nmnist_spike_train(imgs, T) if native_temporal else encoder(imgs)
            model.reset()
            for t in range(T):
                model(spikes_T[t])
            r_in += float(spikes_T.mean()); n += 1
    for h in hooks:
        h.remove()
    geom = {a: int(getattr(model, a)) for a in (
        'patch_dim', 'n_filters', 'n_locations', 'patch_dim1', 'n_filters1',
        'n_locations1', 'patch_dim2', 'n_filters2', 'n_locations2',
        'hidden_size', 'input_dim') if isinstance(getattr(model, a, None), int)}
    return {'r_in': r_in / max(n, 1),
            'layer_rates': {k: v[0] / max(v[1], 1) for k, v in acc.items()},
            'geometry': geom, 'T': T}


def build_representation(loader, model, encoder, T, device, H, native_temporal=False):
    model.eval()
    reps, labels = [], []
    with torch.no_grad():
        for imgs, labs in loader:
            imgs = imgs.to(device)
            B = imgs.size(0)
            spikes_T = _nmnist_spike_train(imgs, T) if native_temporal else encoder(imgs)
            model.reset()
            counts = torch.zeros(B, H, device=device)
            for t in range(T):
                s, _ = model(spikes_T[t])
                counts += s
            reps.append((counts / float(T)).cpu().numpy())
            labels.append(labs.numpy())
    return np.concatenate(reps), np.concatenate(labels)


def _protocol_fields(protocol: str, final_acc: float, best_acc: float,
                     per_epoch_stats: list) -> dict:
    """The three accuracies a run can be summarised by, stored side by side so
    the choice of headline metric is made at analysis time, not at run time."""
    out = {'protocol': protocol}
    if protocol != 'rev1':
        return out
    out['acc_final'] = final_acc                      # final-epoch weights
    out['acc_best_test'] = best_acc                   # max over test checkpoints
    ck = [s for s in per_epoch_stats
          if s.get('val_acc') is not None and s['val_acc'] == s['val_acc']]
    if ck:
        sel = max(ck, key=lambda s: s['val_acc'])
        out['acc_val_selected'] = sel['test_acc']     # checkpoint picked on val
        out['val_selected_epoch'] = sel['epoch']
    return out


def _make_updater(spec: MechanismSpec, model, config, k_wta):
    """Pick the updater class implied by the spec (validated upstream).

    k_wta is None when the WTA knock-out ('nowta') is active. A_minus collapses
    to A_plus when the LTD-bias knock-out ('noltd') is active.
    """
    A_minus = config.A_minus if spec.ltd_bias else config.A_plus
    common = dict(A_plus=config.A_plus, A_minus=A_minus,
                  tau_pre=20., tau_post=20.,
                  w_min=config.w_min, w_max=config.w_max)
    if spec.rule == 'batch_mean':
        # Old batch-averaged updater → rank-1 collapse (no per-sample, no WTA).
        return STDPUpdater(model, **common)
    common['k_wta'] = k_wta
    if spec.three_factor is not None:
        return STDPUpdaterPerSample3F(model, **common)
    if spec.rule == 'additive':
        return STDPUpdaterAdditive(model, **common)
    if spec.rule == 'triplet':
        return STDPUpdaterTriplet(model, **common)
    if spec.bcm:
        return STDPUpdaterBCM(model, **common)
    return STDPUpdaterPerSample(model, **common)


def run_one(dataset: str, mech_keys: list[str], seed: int,
            epochs: int = None, experiment: str = EXPERIMENT,
            arch: str = 'fc', batch_size: int = None,
            random_init: bool = False, protocol: str = 'legacy',
            eval_every: int = None, reward_mode: str = 'normal',
            reward_flip_p: float = 0.0, snr_batches: int = 0) -> dict:
    """protocol='legacy' reproduces the published runs bit for bit: the weights
    of the best test-accuracy checkpoint are restored before the final
    evaluation. protocol='rev1' is the revision protocol: nothing is restored,
    `test_accuracy` is the final-epoch accuracy, and two alternatives are
    logged next to it (validation-selected and best-on-test checkpoints)."""
    spec = build_spec(mech_keys)
    name = condition_name(mech_keys)
    rev1 = (protocol == 'rev1')
    eval_every = eval_every or EVAL_EVERY
    if reward_mode != 'normal':
        if spec.three_factor is None:
            raise ValueError('--reward-mode needs a reward-modulated condition')
        name += '@' + (f'flip{reward_flip_p:g}' if reward_mode == 'flip' else reward_mode)
    if random_init:
        # Frozen-random-weight control: identical substrate, zero STDP updates.
        # Renamed so the shard can never be confused with a trained condition.
        if arch in _MULTILAYER_ARCHS:
            raise NotImplementedError(
                'random_init is not wired for the multi-layer archs (they take '
                'an early-return path that skips the normalisation hook).')
        name = 'random'
        epochs = 0
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)

    # Optional batch-size override (wide multi-layer convs blow up the
    # per-location L2 activations at the default 2048 on a 40 GB A100).
    T = config.T
    BS = batch_size if batch_size is not None else config.batch_size
    n_epochs = epochs if epochs is not None else config.num_epochs_stdp
    input_dim = config.input_height * config.input_width * config.in_channels
    native_temporal = dataset in NATIVE_TEMPORAL_DATASETS
    data_dir = _resolve_data_dir(dataset)

    ds_kwargs = {'T': T} if native_temporal else {}
    train_set, test_set = get_datasets(dataset=dataset, data_dir=data_dir, **ds_kwargs)
    train_loader = DataLoader(train_set, batch_size=BS, shuffle=True, drop_last=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=BS, shuffle=False,
                              num_workers=2, pin_memory=True)

    # ── Build substrate from the spec ──
    norm_target = config.weight_norm_target
    eta_ip = IP_LR_ACTIVE if spec.intrinsic_plasticity else 0.0

    if arch == 'conv':
        H = CNN_N_FILTERS
        li_k  = max(1, H // 10) if spec.lateral_inhibition else None
        k_wta = (max(1, H // 10) if spec.wta else None)
        model = SmallConvSTDPSNN(
            in_channels=config.in_channels,
            img_h=config.input_height,
            img_w=config.input_width,
            n_filters=CNN_N_FILTERS,
            v_threshold=config.v_threshold_cnn,
            target_rate=IP_TARGET_RATE,
            eta_ip=eta_ip,
            v_th_min=0.2,
            v_th_max=norm_target * 1.5,
            lateral_inhibition_k=li_k,
        ).to(device)
    elif arch == 'conv2':
        H = CNN2_N2
        li_k  = max(1, H // 10) if spec.lateral_inhibition else None
        k_wta = (max(1, H // 10) if spec.wta else None)
        model = DeepConvSTDPSNN(
            in_channels=config.in_channels,
            img_h=config.input_height,
            img_w=config.input_width,
            n1=CNN2_N1,
            n2=CNN2_N2,
            v_threshold=config.v_threshold_cnn,
            target_rate=IP_TARGET_RATE,
            eta_ip=eta_ip,
            v_th_min=0.2,
            v_th_max=norm_target * 1.5,
            lateral_inhibition_k=li_k,
        ).to(device)
    elif arch in _LOCAL_CONV_ARCHS:
        # LocalConvSTDPSNN: per-location LIF + local STDP updates.
        # conv_local     → 64 filters,  global avg pool readout
        # conv_local_sp  → 64 filters,  spatial readout (H = L * n_filters)
        # conv_local_128 → 128 filters, global avg pool readout (scaling study)
        # conv_local_256 → 256 filters, global avg pool readout (scaling study)
        #
        # Two controls added for the local-vs-global decomposition (see
        # DECOMPOSITION.md). They exist to separate the three factors that the
        # original conv/conv_local pair changed all at once:
        # conv_local_avgupd → per-location forward, *spatially averaged* update
        #                     (isolates the architecture effect from the rule)
        # conv_local_wta    → per-location forward and update, but with the
        #                     learning-side k-WTA enabled, which the legacy
        #                     conv_local path silently disables
        _nf = {
            'conv_local': CNN_N_FILTERS,
            'conv_local_sp': CNN_N_FILTERS,
            'conv_local_128': CNN_LOCAL_128,
            'conv_local_256': CNN_LOCAL_256,
            'conv_local_avgupd': CNN_N_FILTERS,
            'conv_local_wta': CNN_N_FILTERS,
        }[arch]
        spatial_ro = (arch == 'conv_local_sp')
        local_upd  = (arch != 'conv_local_avgupd')
        li_k = max(1, _nf // 10) if spec.lateral_inhibition else None
        if arch in ('conv_local_avgupd', 'conv_local_wta'):
            # Learning-side WTA follows the spec, exactly as for 'conv'/'fc',
            # so the 'nowta' knock-out is a real knock-out on these tags.
            k_wta = (max(1, _nf // 10) if spec.wta else None)
        else:
            # Legacy behaviour, kept bit-identical so published runs reproduce:
            # WTA handled per-location by IntrinsicPlasticityLIF; not in updater.
            k_wta = None
        model = LocalConvSTDPSNN(
            in_channels=config.in_channels,
            img_h=config.input_height,
            img_w=config.input_width,
            n_filters=_nf,
            v_threshold=config.v_threshold_cnn,
            target_rate=IP_TARGET_RATE,
            eta_ip=eta_ip,
            v_th_min=0.2,
            v_th_max=norm_target * 1.5,
            lateral_inhibition_k=li_k,
            spatial_readout=spatial_ro,
            local_update=local_upd,
        ).to(device)
        H = (model.n_locations * _nf) if spatial_ro else _nf
    elif arch in _MULTILAYER_ARCHS:
        # Multi-layer local STDP architectures (Priority 4 systematic study).
        # All use baseline multiplicative STDP via MultiLayerSTDPUpdater.
        # Sequential vs simultaneous is controlled by updater.train_mode per epoch.
        li_k  = max(1, ML_N2_FC // 10) if spec.lateral_inhibition else None
        k_wta = None  # WTA handled per-location by LIF; not in updater

        _common = dict(
            in_channels=config.in_channels,
            img_h=config.input_height,
            img_w=config.input_width,
            v_threshold=config.v_threshold_cnn,
            target_rate=IP_TARGET_RATE,
            eta_ip=eta_ip,
            v_th_min=0.2,
            v_th_max=norm_target * 1.5,
        )

        if arch in ('local2_fc_s_sim', 'local2_fc_s_seq'):
            model = DeepLocalFCSNN(n1=ML_N1_S, n2=ML_N2_FC,
                                   lateral_inhibition_k=li_k, **_common).to(device)
        elif arch in ('local2_fc_m_sim', 'local2_fc_m_seq'):
            model = DeepLocalFCSNN(n1=ML_N1_M, n2=ML_N2_FC,
                                   lateral_inhibition_k=li_k, **_common).to(device)
        elif arch in ('local2_conv_sim', 'local2_conv_seq'):
            model = LocalConv2SNN(n1=ML_N1_S, n2=ML_N2_CV,
                                  lateral_inhibition_k=li_k, **_common).to(device)
        elif arch in ('local2_conv_w_sim', 'local2_conv_w_seq'):
            model = LocalConv2SNN(n1=ML_N1_W, n2=ML_N2_W,
                                  lateral_inhibition_k=li_k, **_common).to(device)
        else:  # local3_seq
            model = LocalConv2FCSNN(n1=ML_N1_S, n2=ML_N2_CV, n3=ML_N2_FC,
                                    lateral_inhibition_k=li_k, **_common).to(device)

        H = model.n_filters  # top-layer output dim

        # Purpose-built updater — bypasses _make_updater (baseline STDP only)
        updater = MultiLayerSTDPUpdater(
            model,
            A_plus=config.A_plus,
            A_minus=config.A_minus if spec.ltd_bias else config.A_plus,
            tau_pre=20.0, tau_post=20.0,
            w_min=config.w_min, w_max=config.w_max,
        )
        alif = AdaptiveLIFTracker(H, ALIF_BETA, ALIF_TAU_THRESH, device) if spec.adaptive_threshold else None

        encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)

        log.info(f'[{dataset} {name} s={seed}] Multi-layer arch={arch} '
                 f'H={H} updater=MultiLayerSTDPUpdater')

        # ── Multi-layer training loop (returns early from run_one) ───────────
        clf_readout = None
        per_epoch_stats = []
        best_acc, best_epoch = -1.0, -1
        best_state: dict | None = None
        t_start = time.time()
        batch_idx = 0

        for epoch in range(n_epochs):
            # Set sequential vs simultaneous training mode
            if 'seq' in arch:
                if arch == 'local3_seq':
                    s1 = int(n_epochs * ML_SEQ_SPLIT3A)
                    s2 = int(n_epochs * ML_SEQ_SPLIT3B)
                    if epoch < s1:
                        updater.train_mode = 'l1_only'
                    elif epoch < s2:
                        updater.train_mode = 'l2_only'
                    else:
                        updater.train_mode = 'l3_only'
                else:
                    split = int(n_epochs * ML_SEQ_SPLIT2)
                    updater.train_mode = 'l1_only' if epoch < split else 'l2_only'
            else:
                updater.train_mode = 'all'

            if spec.three_factor is not None and epoch > 0 and epoch % SNAPSHOT_EVERY == 0:
                tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal)
                clf_readout = _readout(); clf_readout.fit(tr_r, tr_l)

            model.train()
            epoch_fr = []
            for imgs, labs in train_loader:
                imgs = imgs.to(device); B_batch = imgs.size(0)
                spikes_T = _nmnist_spike_train(imgs, T) if native_temporal else encoder(imgs)
                updater.init_traces(B_batch, input_dim, H, device)
                model.reset()
                if alif is not None:
                    alif.reset()
                cum_s = torch.zeros(B_batch, H, device=device)

                for t in range(T):
                    x_t = spikes_T[t]
                    s_t, _ = model(x_t)
                    if alif is not None:
                        s_t = alif.step_and_gate(s_t)
                    cum_s += s_t
                    updater.decay_traces()
                    updater.update_traces_on_spikes(x_t, s_t)
                    updater.apply_stdp_batch(x_t, s_t)

                model.flush_ip()

                # Weight normalisation — all STDP weight matrices
                _all_W = [model.W]
                if hasattr(model, 'W1'): _all_W.append(model.W1)
                if hasattr(model, 'W2'): _all_W.append(model.W2)
                for _W in _all_W:
                    if spec.norm_type == 'L2':
                        normalize_weights_l2(_W, target_norm=norm_target, dim=0)
                    elif spec.norm_type == 'L1':
                        normalize_weights(_W, target_norm=norm_target, dim=0, norm_type='L1')
                if spec.heterosynaptic:
                    heterosynaptic_normalize(model.W, dim=0, gamma=HETERO_GAMMA)

                epoch_fr.append((cum_s.sum(0) / (B_batch * T)).detach().cpu())
                batch_idx += 1

            avg_fr = torch.stack(epoch_fr).mean(0).numpy()

            if spec.structural and (epoch + 1) % STRUCTURAL_EVERY == 0:
                n_rg = regrow_dead_neurons(model, avg_fr)
                if n_rg:
                    log.info(f'[{dataset} {name} s={seed}] regrew {n_rg} dead neurons @ epoch {epoch+1}')

            if spec.sleep and (epoch + 1) % SLEEP_EVERY == 0:
                sleep_phase(model, decay=SLEEP_DECAY,
                            n_steps=max(1, int(SLEEP_FRACTION * SLEEP_EVERY)))

            epoch_acc = epoch_val = float('nan')
            if (epoch + 1) % eval_every == 0 or epoch == n_epochs - 1:
                tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal)
                te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H, native_temporal)
                clf = _readout(); clf.fit(tr_r, tr_l)
                epoch_acc = float(clf.score(te_r, te_l))
                if rev1:
                    epoch_val = _val_score(tr_r, tr_l, seed)
                if epoch_acc > best_acc:
                    best_acc   = epoch_acc
                    best_epoch = epoch + 1
                    best_state = {
                        'W':     model.W.detach().clone(),
                        'v_th':  model.lif.v_threshold.detach().clone(),
                    }
                    for attr in ('W1', 'W2'):
                        if hasattr(model, attr):
                            best_state[attr] = getattr(model, attr).detach().clone()
                    for attr in ('lif1', 'lif2'):
                        if hasattr(model, attr):
                            best_state[f'v_th_{attr}'] = getattr(model, attr).v_threshold.detach().clone()
                log.info(f'[{dataset} {name} s={seed}] epoch {epoch+1}/{n_epochs} '
                         f'acc={epoch_acc:.4f} best={best_acc:.4f} mode={updater.train_mode} '
                         f'dead={int((avg_fr < 1e-4).sum())}/{H}')
            per_epoch_stats.append({'epoch': epoch + 1,
                                    'dead_count': int((avg_fr < 1e-4).sum()),
                                    'fr_mean': float(avg_fr.mean()), 'test_acc': epoch_acc,
                                    'val_acc': epoch_val})

        # Restore best weights (legacy protocol only)
        if best_state is not None and not rev1:
            with torch.no_grad():
                model.W.copy_(best_state['W'])
                model.lif.v_threshold.copy_(best_state['v_th'])
                for attr in ('W1', 'W2'):
                    if attr in best_state:
                        getattr(model, attr).copy_(best_state[attr])
                for attr in ('lif1', 'lif2'):
                    k = f'v_th_{attr}'
                    if k in best_state:
                        getattr(model, attr).v_threshold.copy_(best_state[k])

        tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal)
        te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H, native_temporal)
        final_acc  = float(_readout().fit(tr_r, tr_l).score(te_r, te_l))
        W_np = model.W.detach().cpu().numpy()

        report = full_representation_report(tr_r, tr_l, te_r, te_l, W=W_np)
        report['test_accuracy'] = final_acc
        report['best_accuracy'] = best_acc
        report['sop_energy']    = synaptic_operations(te_r, fan_in=input_dim)
        report.update(_protocol_fields(protocol, final_acc, best_acc, per_epoch_stats))
        if rev1:
            report['sop_inputs'] = layer_rates(test_loader, model, encoder, T, device, native_temporal)
        report.update({
            'experiment': experiment, 'condition': name, 'method': name,
            'mechanisms': mech_keys, 'arm': arm_of(mech_keys),
            'dataset': dataset, 'hidden_size': H, 'arch': arch,
            'seed': seed, 'n_epochs': n_epochs, 'batch_size': BS, 'train_time_s': time.time() - t_start,
            'lateral_inh_k': li_k, 'k_wta': k_wta, 'eta_ip': eta_ip,
            'norm_type': spec.norm_type, 'rule': spec.rule, 'wta': spec.wta,
            'ltd_bias': spec.ltd_bias, 'three_factor': spec.three_factor,
            'per_epoch_stats': per_epoch_stats,
        })
        run_id = f'{name}_{dataset}_{arch}_s{seed}'
        save_reps(experiment, run_id, tr_r, tr_l, te_r, te_l, W=W_np)
        write_shard(experiment, run_id, report)
        log.info(f'Saved: {run_id} acc={final_acc:.4f} eff_rank={report["effective_rank"]:.1f} '
                 f'dead={report["fr_dead_frac"]:.3f}')
        return report
    else:
        H = HIDDEN_SIZE
        li_k  = max(1, H // 10) if spec.lateral_inhibition else None
        k_wta = (max(1, H // 10) if spec.wta else None)
        model = SimpleSNN_STDP_IP(
            input_dim=input_dim, hidden_size=H, v_threshold=config.v_threshold_fc,
            target_rate=IP_TARGET_RATE, eta_ip=eta_ip,
            v_th_min=0.2, v_th_max=norm_target * 1.5,
            lateral_inhibition_k=li_k).to(device)
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)
    updater = _make_updater(spec, model, config, k_wta)
    if arch == 'conv2':
        updater = make_deep_updater(updater)
    if arch in _LOCAL_CONV_ARCHS and arch != 'conv_local_avgupd':
        # conv_local_avgupd deliberately keeps the plain per-sample updater: the
        # model exposes the spatially averaged patch, so the update statistics
        # match the 'conv' family while the forward pass stays per-location.
        updater = make_local_updater(updater)

    if random_init:
        # Frozen-random-weight control (reviewer fix C3): no STDP update ever
        # runs (n_epochs was forced to 0 above), but the weights still get the
        # baseline L1 normalisation once, so the random net sits at the same
        # operating point as the trained one instead of being starved of drive.
        # Everything downstream — encoding, forward pass, lateral inhibition,
        # representation and readout — is identical to the trained condition,
        # so the difference is exactly what STDP learning contributed.
        if spec.norm_type == 'L2':
            normalize_weights_l2(model.W, target_norm=norm_target, dim=0)
        else:
            normalize_weights(model.W, target_norm=norm_target, dim=0, norm_type='L1')
        if hasattr(model, 'W1'):
            normalize_weights(model.W1, target_norm=norm_target, dim=0, norm_type='L1')
        log.info(f'[{dataset} {name} s={seed}] RANDOM-INIT control: '
                 f'no training, weights normalised once ({spec.norm_type})')

    alif = AdaptiveLIFTracker(H, ALIF_BETA, ALIF_TAU_THRESH, device) if spec.adaptive_threshold else None

    log.info(f'[{dataset} {name} s={seed}] spec={spec} updater={type(updater).__name__}')

    clf_readout = None
    per_epoch_stats = []
    best_acc, best_W, best_v_th, best_epoch = -1.0, None, None, -1
    best_W1, best_v_th1 = None, None
    t_start = time.time()
    batch_idx = 0

    for epoch in range(n_epochs):
        if spec.three_factor is not None and epoch > 0 and epoch % SNAPSHOT_EVERY == 0:
            tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal)
            clf_readout = _readout(); clf_readout.fit(tr_r, tr_l)

        model.train()
        epoch_fr = []
        epoch_reward, snr_raw, snr_eff = [], [], []
        for imgs, labs in train_loader:
            imgs = imgs.to(device); B = imgs.size(0)
            spikes_T = _nmnist_spike_train(imgs, T) if native_temporal else encoder(imgs)
            _snr_on = len(snr_raw) < snr_batches
            if _snr_on:
                _W0 = model.W.detach().clone()
            updater.init_traces(B, input_dim, H, device)
            model.reset()
            if alif is not None:
                alif.reset()
            cum_s = torch.zeros(B, H, device=device)

            for t in range(T):
                x_t = spikes_T[t]
                s_t, _ = model(x_t)
                if alif is not None:
                    s_t = alif.step_and_gate(s_t)
                cum_s += s_t
                updater.decay_traces()
                updater.update_traces_on_spikes(x_t, s_t)
                if spec.three_factor is None:
                    updater.apply_stdp_batch(x_t, s_t)

            if spec.three_factor is not None:
                rates_np = (cum_s / float(T)).detach().cpu().numpy()
                variant = 'stdp_3factor_neg' if spec.three_factor == 'neg' else 'stdp_3factor'
                reward = _per_sample_reward(rates_np, labs.numpy(), clf_readout, variant, device)
                if clf_readout is not None:
                    # Reliability of the reward signal: how often the snapshot
                    # classifier is right about the sample it rewards.
                    epoch_reward.append(float((reward > 0).float().mean()))
                reward = _reward_control(reward, reward_mode, reward_flip_p)
                updater.apply_3factor(reward)

            model.flush_ip()
            if _snr_on:
                snr_raw.append((model.W.detach() - _W0).flatten())

            # ── Synaptic normalisation / homeostasis ──
            if spec.norm_type == 'L2':
                normalize_weights_l2(model.W, target_norm=norm_target, dim=0)
            elif spec.norm_type == 'L1':
                normalize_weights(model.W, target_norm=norm_target, dim=0, norm_type='L1')
            # spec.norm_type == 'none' → knock-out: skip normalisation entirely.
            if spec.heterosynaptic:
                heterosynaptic_normalize(model.W, dim=0, gamma=HETERO_GAMMA)
            # conv2: also normalise L1 weights (always L1 norm — mechanisms target L2)
            if arch == 'conv2' and hasattr(model, 'W1'):
                normalize_weights(model.W1, target_norm=norm_target, dim=0, norm_type='L1')
            # BCM is now applied inside STDPUpdaterBCM (per-neuron LTD pattern),
            # so it survives the per-column normalisation above.
            if _snr_on:
                snr_eff.append((model.W.detach() - _W0).flatten())

            epoch_fr.append((cum_s.sum(0) / (B * T)).detach().cpu())
            batch_idx += 1

        avg_fr = torch.stack(epoch_fr).mean(0).numpy()

        # ── Structural plasticity: regrow dead neurons ──
        if spec.structural and (epoch + 1) % STRUCTURAL_EVERY == 0:
            n = regrow_dead_neurons(model, avg_fr)
            if n:
                log.info(f'[{dataset} {name} s={seed}] regrew {n} dead neurons @ epoch {epoch+1}')

        # Sleep phase
        if spec.sleep and (epoch + 1) % SLEEP_EVERY == 0:
            sleep_phase(model, decay=SLEEP_DECAY, n_steps=max(1, int(SLEEP_FRACTION * SLEEP_EVERY)))

        epoch_acc = epoch_val = float('nan')
        if (epoch + 1) % eval_every == 0 or epoch == n_epochs - 1:
            tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal)
            te_r, te_l = build_representation(test_loader, model, encoder, T, device, H, native_temporal)
            clf = _readout(); clf.fit(tr_r, tr_l)
            epoch_acc = float(clf.score(te_r, te_l))
            if rev1:
                epoch_val = _val_score(tr_r, tr_l, seed)
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                best_W = model.W.detach().clone()
                best_v_th = model.lif.v_threshold.detach().clone()
                best_epoch = epoch + 1
                if hasattr(model, 'W1'):
                    best_W1 = model.W1.detach().clone()
                    best_v_th1 = model.lif1.v_threshold.detach().clone()
            log.info(f'[{dataset} {name} s={seed}] epoch {epoch+1}/{n_epochs} '
                     f'acc={epoch_acc:.4f} best={best_acc:.4f} '
                     f'dead={int((avg_fr < 1e-4).sum())}/{H}')
        _st = {'epoch': epoch + 1,
               'dead_count': int((avg_fr < 1e-4).sum()),
               'fr_mean': float(avg_fr.mean()), 'test_acc': epoch_acc,
               'val_acc': epoch_val}
        if spec.three_factor is not None:
            _st['reward_reliability'] = (float(np.mean(epoch_reward))
                                         if epoch_reward else float('nan'))
        if len(snr_raw) > 1:
            _st['update_snr_raw'] = _update_snr(snr_raw)
            _st['update_snr_eff'] = _update_snr(snr_eff)
        per_epoch_stats.append(_st)

    if best_W is not None and not rev1:
        with torch.no_grad():
            model.W.copy_(best_W); model.lif.v_threshold.copy_(best_v_th)
            if best_W1 is not None:
                model.W1.copy_(best_W1); model.lif1.v_threshold.copy_(best_v_th1)

    tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal)
    te_r, te_l = build_representation(test_loader, model, encoder, T, device, H, native_temporal)
    final_acc = float(_readout().fit(tr_r, tr_l).score(te_r, te_l))
    W_np = model.W.detach().cpu().numpy()

    report = full_representation_report(tr_r, tr_l, te_r, te_l, W=W_np)
    report['test_accuracy'] = final_acc
    # With random_init there is no epoch loop, so best_acc never gets set; report
    # the single measured value rather than the -1.0 sentinel, which downstream
    # plots would otherwise average into nonsense.
    report['best_accuracy'] = final_acc if random_init else best_acc
    report['random_init'] = random_init
    report['sop_energy'] = synaptic_operations(te_r, fan_in=input_dim)
    report.update(_protocol_fields(protocol, final_acc, best_acc, per_epoch_stats))
    report['reward_mode'] = reward_mode
    report['reward_flip_p'] = reward_flip_p
    if rev1:
        report['sop_inputs'] = layer_rates(test_loader, model, encoder, T, device, native_temporal)
    report.update({
        'experiment': experiment, 'condition': name, 'method': name,
        'mechanisms': mech_keys, 'arm': arm_of(mech_keys),
        'dataset': dataset, 'hidden_size': H, 'arch': arch,
        'seed': seed, 'n_epochs': n_epochs, 'batch_size': BS, 'train_time_s': time.time() - t_start,
        'lateral_inh_k': li_k, 'k_wta': k_wta, 'eta_ip': eta_ip,
        'norm_type': spec.norm_type, 'rule': spec.rule, 'wta': spec.wta,
        'ltd_bias': spec.ltd_bias, 'three_factor': spec.three_factor,
        'per_epoch_stats': per_epoch_stats,
    })

    run_id = f'{name}_{dataset}_{arch}_s{seed}'
    save_reps(experiment, run_id, tr_r, tr_l, te_r, te_l, W=W_np)
    write_shard(experiment, run_id, report)  # race-safe: one file per run
    log.info(f'Saved: {run_id} acc={final_acc:.4f} eff_rank={report["effective_rank"]:.1f} '
             f'dead={report["fr_dead_frac"]:.3f} w_bim={report["weight_bimodality"]:.3f}')
    return report


def _resolve_conditions(args) -> list[list[str]]:
    if args.conditions:
        return [c.split('+') for c in args.conditions]
    if args.plan == 'subtractive':
        return SUBTRACTIVE_CONDITIONS
    if args.plan == 'additive':
        return ADDITIVE_CONDITIONS
    if args.plan in ('single', 'trial'):          # both arms (de-duplicated)
        return SINGLE_CONDITIONS
    if args.plan == 'factorial':
        return factorial_conditions()
    return all_conditions()  # 'all' — both arms + factorial, de-duplicated


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='mnist',
                   choices=['mnist', 'cifar', 'nmnist', 'n_mnist', 'n-mnist',
                            'nmnist_shuf', 'nmnist_static', 'cifar10dvs', 'dvsgesture'])
    p.add_argument('--plan', default='trial',
                   choices=['trial', 'single', 'subtractive', 'additive', 'factorial', 'all'],
                   help='trial/single = both arms (singles); subtractive = knock-outs; '
                        'additive = augmentations; factorial = 2^3; all = singles + factorial')
    p.add_argument('--conditions', nargs='+', default=None,
                   help="explicit conditions, e.g. thresh+rstdp l2 baseline")
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--epochs', type=int, default=None,
                   help='override num_epochs_stdp (use small value for smoke tests)')
    p.add_argument('--batch_size', type=int, default=None,
                   help='override the dataset default batch size (e.g. for wide '
                        'multi-layer convs that OOM at the default 2048)')
    p.add_argument('--experiment', default=EXPERIMENT,
                   help='results/reps name; set e.g. exp6_unified_test for smoke runs')
    p.add_argument('--random-init', action='store_true',
                   help='frozen-random-weight control: build the model, apply the '
                        'baseline weight normalisation once, run NO STDP updates, '
                        'then score the representation with the usual readout. '
                        'Shards are written under the condition name "random".')
    p.add_argument('--protocol', default='legacy', choices=['legacy', 'rev1'],
                   help='legacy = published behaviour (best test checkpoint restored); '
                        'rev1 = revision protocol (final-epoch accuracy, validation-'
                        'selected and best-on-test logged alongside, per-layer rates)')
    p.add_argument('--eval-every', type=int, default=None,
                   help='evaluation cadence in epochs (default 5; 1 for convergence curves)')
    p.add_argument('--reward-mode', default='normal',
                   choices=['normal', 'shuffle', 'ones', 'flip'],
                   help='reward-signal control for rstdp conditions')
    p.add_argument('--reward-flip-p', type=float, default=0.0,
                   help='flip probability for --reward-mode flip')
    p.add_argument('--snr-batches', type=int, default=0,
                   help='log the update SNR over the first N minibatches of every epoch')
    p.add_argument('--skip-existing', action='store_true',
                   help='skip runs whose shard already exists (safe job resubmission)')
    p.add_argument('--print-plan', action='store_true',
                   help='print the resolved condition names (one per line) and exit — '
                        'single source of truth for the SLURM array')
    p.add_argument('--arch', default='fc',
                   choices=['fc', 'conv', 'conv2', 'conv_local', 'conv_local_sp',
                            'conv_local_128', 'conv_local_256',
                            # local-vs-global decomposition controls
                            'conv_local_avgupd', 'conv_local_wta',
                            # Priority 4 multi-layer local STDP study
                            'local2_fc_s_sim', 'local2_fc_s_seq',
                            'local2_fc_m_sim', 'local2_fc_m_seq',
                            'local2_conv_sim', 'local2_conv_seq',
                            'local2_conv_w_sim', 'local2_conv_w_seq',
                            'local3_seq'],
                   help='fc=SimpleSNN_STDP_IP (400n), conv=SmallConvSTDPSNN (64f), '
                        'conv2=DeepConvSTDPSNN (conv128+FC256), '
                        'conv_local=LocalConvSTDPSNN (64f), '
                        'conv_local_128/256=LocalConvSTDPSNN scaling variants, '
                        'local2_fc_{s,m}_{sim,seq}=DeepLocalFCSNN, '
                        'local2_conv_{sim,seq}=LocalConv2SNN, '
                        'local3_seq=LocalConv2FCSNN')
    args = p.parse_args()

    conditions = _resolve_conditions(args)
    if args.random_init:
        # The random control has no learning, so a "mechanism" condition is
        # meaningless: update-level mechanisms become no-ops while forward-level
        # ones (noli, nonorm, l2) silently change the control itself. Worse, all
        # conditions share the run_id 'random_<ds>_<arch>_s<seed>' and would
        # overwrite each other's shard. Pin to the baseline substrate.
        if conditions != [['baseline']]:
            log.warning('--random-init: ignoring %d requested condition(s) and '
                        'running the baseline substrate only.', len(conditions))
        conditions = [['baseline']]
    if args.print_plan:
        for c in conditions:
            print(condition_name(c))
        return
    log.info(f'Exp6 plan: dataset={args.dataset} arch={args.arch} '
             f'conditions={[condition_name(c) for c in conditions]} '
             f'seeds={args.seeds} epochs={args.epochs or "default"} experiment={args.experiment}')
    from paper_experiments.exp6_unified.results_io import shards_dir
    for cond in conditions:
        for s in args.seeds:
            if args.skip_existing:
                nm = 'random' if args.random_init else condition_name(cond)
                if args.reward_mode != 'normal':
                    nm += '@' + (f'flip{args.reward_flip_p:g}'
                                 if args.reward_mode == 'flip' else args.reward_mode)
                if (shards_dir(args.experiment) / f'{nm}_{args.dataset}_{args.arch}_s{s}.json').exists():
                    log.info(f'skip existing: {nm} {args.dataset} {args.arch} s={s}')
                    continue
            run_one(args.dataset, cond, s, epochs=args.epochs,
                    experiment=args.experiment, arch=args.arch,
                    batch_size=args.batch_size, random_init=args.random_init,
                    protocol=args.protocol, eval_every=args.eval_every,
                    reward_mode=args.reward_mode, reward_flip_p=args.reward_flip_p,
                    snr_batches=args.snr_batches)
    log.info('Experiment 6 (unified STDP benchmark) complete.')


if __name__ == '__main__':
    main()
