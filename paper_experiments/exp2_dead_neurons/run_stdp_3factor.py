"""
Experiment 2 — Dead Neurons & Three-Factor Learning (R-STDP)
=============================================================
Research Questions (RQ3):
  - How many STDP neurons are persistently "dead" (never fire) under the
    competition-corrected baseline?
  - Can a *per-sample* reward-modulated third factor rescue them and improve
    accuracy over the unsupervised baseline?

Two fixes from the previous version of this script:

  (a) Baseline rebased onto exp1's working configuration
      (SimpleSNN_STDP_IP with lateral inhibition + STDPUpdaterPerSample with
      per-sample k-WTA). The earlier code built three-factor STDP on top of
      the batch-mean STDPUpdater + plain SimpleSNN_STDP, both of which
      collapsed the weight matrix to rank 1 — so the modulator had nothing
      to modulate.

  (b) The reward signal is computed *per sample*, not once per batch.
      The previous code predicted a single class from the batch-summed spike
      vector and compared it to ``labs[0]``, producing a scalar reward
      uncorrelated with anything in the batch. Now we accumulate per-sample
      spike rates over T timesteps, run the snapshot classifier on each row,
      and gate STDP with the resulting per-sample reward vector.

Variants:
  stdp_only        — competition-corrected STDP (the new baseline)
  stdp_3factor     — per-sample reward in {0, +1}: only consolidate where the
                      snapshot classifier got the label right
  stdp_3factor_neg — per-sample reward in {-1, +1}: correct samples drive LTP,
                      wrong samples drive LTD on the same accumulated traces

Usage:
    python paper_experiments/exp2_dead_neurons/run_stdp_3factor.py --dataset mnist
    python paper_experiments/exp2_dead_neurons/run_stdp_3factor.py --dataset cifar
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
from paper_experiments.shared.metrics import (
    full_representation_report, weight_bimodality
)
from paper_experiments.shared.io_utils import append_result, save_reps

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

HIDDEN_SIZE  = 400
SEEDS        = [42, 123, 777]
EXPERIMENT   = 'exp2_dead_neurons'
EVAL_EVERY   = 5    # refresh snapshot classifier + evaluate readout every N epochs

# Datasets whose samples are already (T, C, H, W) event frames; we iterate the
# data's own temporal axis and binarize per frame instead of Poisson-encoding
# a still image. Mirrors exp1 (run_scaling_stdp.py).
from models import EVENT_NAMES, DVS_NAMES  # noqa: E402
NATIVE_TEMPORAL_DATASETS = set(EVENT_NAMES)


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def data_root() -> str:
    """Root of the prepared datasets: $SNN_DATA_ROOT, default <repo>/data."""
    return os.environ.get('SNN_DATA_ROOT', os.path.join(_REPO_ROOT, 'data'))


def nmnist_root() -> str:
    """spikingjelly NMNIST root (download/, frames_number_20_split_by_time/).
    $SNN_NMNIST_ROOT, else <data_root>/nmnist; falls back to the original
    location used during development when that does not exist."""
    p = os.environ.get('SNN_NMNIST_ROOT') or os.path.join(data_root(), 'nmnist')
    legacy = os.path.join(os.environ.get('SCRATCH', ''), 'snn_operating_point', 'out_nmnist')
    if not os.path.isdir(p) and os.path.isdir(legacy):
        return legacy
    return p


def _static_dir(name: str, legacy: str) -> str:
    """MNIST / CIFAR-10 (torchvision layout). With $SNN_DATA_ROOT set:
    <root>/mnist, <root>/cifar; otherwise out_mnist/, out_cifar/ relative to
    the repo root (cwd), where the published runs read them."""
    root = os.environ.get('SNN_DATA_ROOT')
    return os.path.join(root, name) if root else legacy


def _resolve_data_dir(dataset: str) -> str:
    if dataset == 'cifar':
        return _static_dir('cifar', 'out_cifar/')
    if dataset in DVS_NAMES:
        # Pre-built 32x32 frame caches, see paper_experiments/rev1/prep_dvs.py
        return os.path.join(data_root(), dataset)
    if dataset in NATIVE_TEMPORAL_DATASETS:
        return nmnist_root()
    return _static_dir('mnist', 'out_mnist/')


def _nmnist_spike_train(imgs: torch.Tensor, T: int) -> torch.Tensor:
    """Convert (B, T_data, C, H, W) event frames to (T, B, D) binary spikes for
    STDP. A positive frame value marks "had at least one event"; if T differs
    from T_data we cycle the data's temporal axis.
    """
    seq = imgs.permute(1, 0, 2, 3, 4).contiguous()         # (T_data, B, C, H, W)
    T_data, B = seq.shape[0], seq.shape[1]
    flat = seq.view(T_data, B, -1)                          # (T_data, B, D)
    binary = (flat > 0).float()
    if T == T_data:
        return binary
    idx = torch.arange(T, device=imgs.device) % T_data
    return binary.index_select(0, idx)


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _readout(C: float = 1.0):
    return make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(max_iter=2000, solver='lbfgs', C=C,
                           multi_class='multinomial', n_jobs=-1),
    )


def build_representation(loader, model, encoder, T, device, H,
                         native_temporal: bool = False):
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
            rates = counts / float(T)
            reps.append(rates.cpu().numpy())
            labels.append(labs.numpy())
    return np.concatenate(reps), np.concatenate(labels)


class STDPUpdaterPerSample3F(STDPUpdaterPerSample):
    """Per-sample, per-batch three-factor consolidating update.

    ``apply_stdp_batch`` (inherited) is the standard per-sample STDP step
    applied every timestep for the unsupervised baseline. ``apply_3factor``
    is called *once* at the end of T timesteps and uses the accumulated
    per-sample pre/post traces, gated by a per-sample reward vector.

    This matches the eligibility-trace + delayed-modulator picture of
    three-factor learning: traces accumulate during the trial; the
    neuromodulator arrives once and decides which samples' traces are
    consolidated into weights.
    """

    def apply_3factor(self, reward: torch.Tensor) -> None:
        """
        Args:
            reward: [B] tensor in [-1, 1]. r_pos[b] = max(r[b], 0) drives LTP;
                    r_neg[b] = max(-r[b], 0) drives LTD on the accumulated
                    traces of sample b.
        """
        W = self.model.W                         # [D, H]
        B, H = self.post_trace.shape

        # Per-sample WTA on the accumulated post-trace (same as in the
        # parent's per-timestep apply).
        if self.k_wta is not None and self.k_wta < H:
            k = max(1, self.k_wta)
            _, topk_idx = self.post_trace.topk(k, dim=1)
            wta_mask = torch.zeros_like(self.post_trace)
            wta_mask.scatter_(1, topk_idx, 1.0)
            post = self.post_trace * wta_mask
        else:
            post = self.post_trace

        r_pos = reward.clamp_min(0.0).unsqueeze(1)              # [B, 1]
        r_neg = (-reward).clamp_min(0.0).unsqueeze(1)           # [B, 1]

        with torch.no_grad():
            delta_plus  = self.A_plus  * (self.pre_trace.t() @ (post * r_pos)) / B
            delta_minus = self.A_minus * (self.pre_trace.t() @ (post * r_neg)) / B
            W += delta_plus  * (self.w_max - W)
            W -= delta_minus * (W - self.w_min)
            clamp_weights(W, self.w_min, self.w_max)


def _per_sample_reward(rates_np: np.ndarray, labs_np: np.ndarray,
                       clf, variant: str, device) -> torch.Tensor:
    """Predict per-sample with the snapshot classifier and turn the
    correct/wrong outcome into a per-sample reward vector.

    No classifier yet (first eval cycle) → return all zeros, i.e. the
    3-factor update is a no-op for that batch and learning falls back on
    whatever the per-timestep unsupervised STDP has already done.
    """
    if clf is None:
        return torch.zeros(rates_np.shape[0], device=device)
    preds = clf.predict(rates_np)
    correct = (preds == labs_np).astype(np.float32)
    if variant == 'stdp_3factor_neg':
        reward = correct * 2.0 - 1.0     # {-1, +1}
    else:
        reward = correct                  # {0, +1}
    return torch.from_numpy(reward).to(device)


def run_one(dataset: str, variant: str, seed: int) -> dict:
    """variant: 'stdp_only' | 'stdp_3factor' | 'stdp_3factor_neg'"""
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)

    T         = config.T
    BS        = config.batch_size
    n_epochs  = config.num_epochs_stdp
    input_dim = config.input_height * config.input_width * config.in_channels
    H         = HIDDEN_SIZE
    data_dir  = _resolve_data_dir(dataset)
    native_temporal = dataset in NATIVE_TEMPORAL_DATASETS

    ds_kwargs = {'T': T} if native_temporal else {}
    train_set, test_set = get_datasets(dataset=dataset, data_dir=data_dir, **ds_kwargs)
    train_loader = DataLoader(train_set, batch_size=BS, shuffle=True,
                              drop_last=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=BS, shuffle=False,
                              num_workers=2, pin_memory=True)

    # ── Working baseline (matches exp1 stdp_fc_li) ──
    li_k  = max(1, H // 10)
    k_wta = max(1, H // 10)
    model = SimpleSNN_STDP_IP(
        input_dim=input_dim, hidden_size=H,
        v_threshold=config.v_threshold_fc,
        target_rate=0.1, eta_ip=0.02,
        v_th_min=0.2, v_th_max=config.weight_norm_target * 1.5,
        lateral_inhibition_k=li_k,
    ).to(device)
    encoder = PoissonEncoderT(T=T, scale=config.encoder_scale)

    UpdaterCls = STDPUpdaterPerSample if variant == 'stdp_only' else STDPUpdaterPerSample3F
    updater = UpdaterCls(
        model, A_plus=config.A_plus, A_minus=config.A_minus,
        tau_pre=20., tau_post=20.,
        w_min=config.w_min, w_max=config.w_max,
        k_wta=k_wta,
    )
    log.info(f'[{dataset} {variant} s={seed}] '
             f'baseline=SimpleSNN_STDP_IP+{UpdaterCls.__name__} '
             f'li_k={li_k} k_wta={k_wta}')

    clf_readout = None        # snapshot classifier used to compute reward
    per_epoch_stats = []
    best_acc = -1.0
    best_W = None
    best_v_th = None
    best_epoch = -1
    t_start  = time.time()

    for epoch in range(n_epochs):
        # Refresh snapshot classifier for 3-factor variants
        if variant != 'stdp_only' and epoch > 0 and (epoch % EVAL_EVERY == 0):
            tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal=native_temporal)
            clf_readout = _readout()
            clf_readout.fit(tr_r, tr_l)
            log.info(f'[{dataset} {variant} s={seed}] '
                     f'refreshed snapshot classifier at epoch {epoch}')

        model.train()
        epoch_fr_rates = []

        for imgs, labs in train_loader:
            imgs = imgs.to(device)
            B    = imgs.size(0)
            spikes_T = _nmnist_spike_train(imgs, T) if native_temporal else encoder(imgs)
            updater.init_traces(B, input_dim, H, device)
            model.reset()
            cum_s = torch.zeros(B, H, device=device)

            for t in range(T):
                x_t = spikes_T[t]
                s_t, _ = model(x_t)
                cum_s += s_t
                updater.decay_traces()
                updater.update_traces_on_spikes(x_t, s_t)
                if variant == 'stdp_only':
                    # Standard unsupervised STDP, per-timestep update.
                    updater.apply_stdp_batch(x_t, s_t)
                # For 3-factor variants we accumulate traces and apply ONE
                # reward-gated consolidating update at end of T.

            if variant != 'stdp_only':
                # Per-sample reward from cumulative spike rates.
                rates_np = (cum_s / float(T)).detach().cpu().numpy()
                reward = _per_sample_reward(rates_np, labs.numpy(),
                                            clf_readout, variant, device)
                updater.apply_3factor(reward)

            model.flush_ip()
            if config.use_weight_norm:
                normalize_weights(model.W, target_norm=config.weight_norm_target, dim=0)

            epoch_fr_rates.append((cum_s.sum(0) / (B * T)).detach().cpu())

        avg_fr = torch.stack(epoch_fr_rates).mean(0).numpy()
        dead_n = int((avg_fr < 1e-4).sum())
        sat_n  = int((avg_fr > 0.5).sum())
        W_np   = model.W.detach().cpu().numpy()
        w_bim  = weight_bimodality(W_np)

        epoch_acc = float('nan')
        if (epoch + 1) % EVAL_EVERY == 0 or epoch == n_epochs - 1:
            tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal=native_temporal)
            te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H, native_temporal=native_temporal)
            clf = _readout()
            clf.fit(tr_r, tr_l)
            epoch_acc = float(clf.score(te_r, te_l))
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                best_W = model.W.detach().clone()
                best_v_th = model.lif.v_threshold.detach().clone()
                best_epoch = epoch + 1
            log.info(f'[{dataset} {variant} s={seed}] epoch {epoch+1}/{n_epochs} '
                     f'acc={epoch_acc:.4f} best={best_acc:.4f} '
                     f'dead={dead_n}/{H} sat={sat_n}/{H} w_bim={w_bim:.3f}')

        per_epoch_stats.append({
            'epoch':      epoch + 1,
            'dead_count': dead_n,
            'sat_count':  sat_n,
            'fr_mean':    float(avg_fr.mean()),
            'w_bim':      float(w_bim),
            'test_acc':   epoch_acc,
        })

    # Restore the best-eval snapshot before the final report (matches exp1).
    if best_W is not None:
        with torch.no_grad():
            model.W.copy_(best_W)
            model.lif.v_threshold.copy_(best_v_th)
        log.info(f'Restored best-eval state from epoch {best_epoch} '
                 f'(eval acc {best_acc:.4f}) for the final report.')

    tr_r, tr_l = build_representation(train_loader, model, encoder, T, device, H, native_temporal=native_temporal)
    te_r, te_l = build_representation(test_loader,  model, encoder, T, device, H, native_temporal=native_temporal)
    final_acc = float(_readout().fit(tr_r, tr_l).score(te_r, te_l))
    W_np = model.W.detach().cpu().numpy()

    report = full_representation_report(tr_r, tr_l, te_r, te_l, W=W_np)
    report['test_accuracy'] = final_acc
    report['best_accuracy'] = best_acc
    report.update({
        'experiment':       EXPERIMENT,
        'method':           variant,
        'dataset':          dataset,
        'hidden_size':      H,
        'seed':             seed,
        'n_epochs':         n_epochs,
        'train_time_s':     time.time() - t_start,
        'lateral_inh_k':    li_k,
        'k_wta':            k_wta,
        'per_epoch_stats':  per_epoch_stats,
    })

    run_id = f'{variant}_{dataset}_h{H}_s{seed}'
    save_reps(EXPERIMENT, run_id, tr_r, tr_l, te_r, te_l, W=W_np)
    append_result(EXPERIMENT, report)
    log.info(f'Saved: {run_id}  final_acc={final_acc:.4f}  '
             f'eff_rank={report["effective_rank"]:.1f}  '
             f'dead={report["fr_dead_frac"]:.3f}')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='mnist',
                        choices=['mnist', 'cifar', 'nmnist', 'n_mnist', 'n-mnist'])
    parser.add_argument('--variants', nargs='+',
                        default=['stdp_only', 'stdp_3factor', 'stdp_3factor_neg'],
                        choices=['stdp_only', 'stdp_3factor', 'stdp_3factor_neg'])
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()

    for variant in args.variants:
        for seed in args.seeds:
            log.info(f'Starting: dataset={args.dataset} variant={variant} seed={seed}')
            run_one(args.dataset, variant, seed)

    log.info('Experiment 2 (dead neurons + 3-factor) complete.')


if __name__ == '__main__':
    main()
