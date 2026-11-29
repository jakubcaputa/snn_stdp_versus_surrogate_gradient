"""
Experiment 7 — Surrogate Gradient SNN Runner
=============================================
Trains SG-compatible SNNs on CIFAR-10 / MNIST / N-MNIST and saves results in the
same shard format as exp6 for direct comparison.

Key design choices:
  - Same Poisson encoding (T=10, scale from ModelConfig)
  - Adam + CosineAnnealingLR + CrossEntropyLoss (end-to-end)
  - 100 epochs (STDP uses 25; SG needs more for proper convergence)
  - Reports BOTH end-to-end acc (model head) AND LR-readout acc on frozen reps
    → LR-readout is the fair comparison metric with STDP

Usage:
    python paper_experiments/exp7_sg/run_sg.py \
        --arch conv_local_64 --dataset cifar --seeds 42 123 777 \
        --experiment exp7_sg

    Arch choices: fc, conv_local_64, conv_local_128, conv2_local
"""

import argparse
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))

from datasets import get_datasets
from models import ModelConfig, PoissonEncoderT
from paper_experiments.shared.metrics import (full_representation_report,
                                               synaptic_operations)
from paper_experiments.exp6_unified.results_io import write_shard
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import (
    _resolve_data_dir, NATIVE_TEMPORAL_DATASETS)
from paper_experiments.exp7_sg.sg_models import (
    SGFC, SGConvLocal, SGConv2Local, PoissonEncoderConvT,
    KWTALIF, SGLocal, enable_kwta)
from spikingjelly.activation_based import neuron

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                    stream=sys.stdout, force=True)
log = logging.getLogger(__name__)

EXPERIMENT   = 'exp7_sg'
EPOCHS_SG    = 100
BATCH_SIZE   = 256
LR           = 1e-3
GRAD_CLIP    = 1.0
EVAL_EVERY   = 10

_CONV_ARCHS = frozenset({'conv_local_64', 'conv_local_128', 'conv2_local'})


def set_seed(s: int):
    torch.manual_seed(s); np.random.seed(s); random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _readout(C: float = 1.0):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, solver='lbfgs', C=C,
                           multi_class='multinomial', n_jobs=-1))


def _nmnist_to_seq(imgs: torch.Tensor, T: int, flat: bool) -> torch.Tensor:
    """(B, T_data, C, H, W) → (T, B, D) if flat else (T, B, C, H, W)"""
    seq = imgs.permute(1, 0, 2, 3, 4).contiguous()   # (T_data, B, C, H, W)
    T_data = seq.shape[0]
    if T != T_data:
        idx = torch.arange(T, device=imgs.device) % T_data
        seq = seq.index_select(0, idx)
    seq = (seq > 0).float()
    if flat:
        B = seq.shape[1]
        return seq.view(seq.shape[0], B, -1)
    return seq


def build_representation(loader, model, encoder_flat, encoder_conv,
                         device, is_conv: bool, is_nmnist: bool,
                         T: int, in_channels: int, img_h: int, img_w: int):
    model.eval()
    reps, labels = [], []
    with torch.no_grad():
        for imgs, labs in loader:
            imgs = imgs.to(device)
            if is_nmnist:
                x_seq = _nmnist_to_seq(imgs, T, flat=not is_conv)
                if is_conv:
                    pass  # already [T, B, C, H, W]
            else:
                flat_seq = encoder_flat(imgs)      # [T, B, D]
                if is_conv:
                    T_, B, D = flat_seq.shape
                    x_seq = flat_seq.view(T_, B, in_channels, img_h, img_w)
                else:
                    x_seq = flat_seq
            rep = model.get_representation(x_seq)  # [B, H]
            reps.append(rep.cpu().numpy())
            labels.append(labs.numpy())
    return np.concatenate(reps), np.concatenate(labels)


class _RateTap:
    """Forward hooks on every LIF layer: collects the mean firing rate of each
    layer per forward call (with gradient, so it can be regularised)."""

    def __init__(self, model):
        self.names, self.buf = [], {}
        for name, mod in model.named_modules():
            if isinstance(mod, (neuron.LIFNode, KWTALIF)):
                self.names.append(name)
                mod.register_forward_hook(self._mk(name))

    def _mk(self, name):
        def _hook(_m, _inp, out):
            self.buf.setdefault(name, []).append(out.mean())
        return _hook

    def clear(self):
        self.buf = {}

    def mean_rate(self) -> torch.Tensor:
        """Mean over layers of each layer's mean rate (differentiable)."""
        return torch.stack([torch.stack(v).mean() for v in self.buf.values()]).mean()

    def layer_rates(self) -> dict:
        return {k: float(torch.stack(v).mean()) for k, v in self.buf.items()}


def _val_score(tr_r, tr_l, seed: int) -> float:
    """Readout fitted on 90% of the training representations, scored on the
    held-out 10% (same seeded split at every checkpoint; no test data)."""
    idx = np.random.RandomState(seed).permutation(len(tr_l))
    n_val = len(idx) // 10
    va, tr = idx[:n_val], idx[n_val:]
    return float(_readout().fit(tr_r[tr], tr_l[tr]).score(tr_r[va], tr_l[va]))


def run_one(dataset: str, arch: str, seed: int,
            epochs: int = EPOCHS_SG, experiment: str = EXPERIMENT,
            batch_size: int = BATCH_SIZE, lr: float = LR,
            kwta: bool = False, rate_reg: float = 0.0, local: str = 'off',
            protocol: str = 'legacy', eval_every: int = EVAL_EVERY,
            tag: str = '') -> dict:
    """Defaults reproduce the published SG runs. Revision options:

    batch_size / epochs - matched-budget control (STDP budget: 25 epochs, 2048)
    kwta                - forward k-winner-take-all in every LIF layer
    rate_reg            - lambda * mean firing rate added to the loss
    local               - 'online' | 'bptt': supervised layer-local learning
                          with fixed random readouts (SGLocal)
    protocol='rev1'     - no best-checkpoint restore: accuracies are those of
                          the final epoch; a validation-selected alternative
                          and per-layer firing rates are logged alongside
    tag                 - names the variant in run ids / shards
    """
    variant = (kwta or rate_reg > 0 or local != 'off'
               or batch_size != BATCH_SIZE or epochs != EPOCHS_SG or lr != LR)
    if variant and not tag and experiment == EXPERIMENT:
        raise ValueError('non-default SG options need --tag and/or a separate '
                         '--experiment so published shards are never overwritten')
    rev1 = (protocol == 'rev1')
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(dataset=dataset)

    T = config.T
    native_temporal = dataset in NATIVE_TEMPORAL_DATASETS
    data_dir = _resolve_data_dir(dataset)
    n_classes = config.num_classes

    ds_kwargs = {'T': T} if native_temporal else {}
    train_set, test_set = get_datasets(dataset=dataset, data_dir=data_dir, **ds_kwargs)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    input_dim = config.in_channels * config.input_height * config.input_width
    is_conv = arch in _CONV_ARCHS

    # ── Build model ───────────────────────────────────────────────────────────
    H = {'fc': 400, 'conv_local_64': 64, 'conv_local_128': 128, 'conv2_local': 128}[arch]
    if local != 'off':
        model = SGLocal(arch, config.in_channels, input_dim,
                        n_classes=n_classes, mode=local).to(device)
    elif arch == 'fc':
        model = SGFC(input_dim=input_dim, hidden=400, n_classes=n_classes).to(device)
    elif arch in ('conv_local_64', 'conv_local_128'):
        model = SGConvLocal(config.in_channels, config.input_height, config.input_width,
                            n_filters=H, n_classes=n_classes).to(device)
    elif arch == 'conv2_local':
        model = SGConv2Local(config.in_channels, config.input_height, config.input_width,
                             n1=64, n2=128, n_classes=n_classes).to(device)
    else:
        raise ValueError(f'Unknown arch: {arch}')
    if kwta:
        if local != 'off':
            raise ValueError('kwta is not wired for the local-loss model')
        model = enable_kwta(model).to(device)
    tap = _RateTap(model)

    # ── Encoders ─────────────────────────────────────────────────────────────
    encoder_flat = PoissonEncoderT(T=T, scale=config.encoder_scale)
    encoder_conv = PoissonEncoderConvT(T=T, scale=config.encoder_scale)

    def to_seq(imgs):
        if native_temporal:
            return _nmnist_to_seq(imgs, T, flat=not is_conv)
        flat_seq = encoder_flat(imgs)
        if is_conv:
            return flat_seq.view(T, imgs.size(0), config.in_channels,
                                 config.input_height, config.input_width)
        return flat_seq

    def predict(x_seq):
        """(logits [B, classes], training loss or None)"""
        out = model(x_seq)
        if local == 'off':
            return out, None
        return out[-1].mean(0), out

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    method = f'sg_{arch}' + (f'@{tag}' if tag else '')
    log.info(f'[{dataset} {method} s={seed}] model={type(model).__name__} H={H} T={T} '
             f'epochs={epochs} bs={batch_size} kwta={kwta} rate_reg={rate_reg} '
             f'local={local} protocol={protocol}')

    _kw = dict(is_conv=is_conv, is_nmnist=native_temporal,
               T=T, in_channels=config.in_channels,
               img_h=config.input_height, img_w=config.input_width)

    def eval_e2e():
        model.eval()
        n_correct, n_total = 0, 0
        tap.clear()
        r_in, nb = 0.0, 0
        with torch.no_grad():
            for imgs, labs in test_loader:
                imgs, labs = imgs.to(device), labs.to(device)
                x_seq = to_seq(imgs)
                logits, _ = predict(x_seq)
                n_correct += (logits.argmax(1) == labs).sum().item()
                n_total   += imgs.size(0)
                r_in += float(x_seq.mean()); nb += 1
        rates = tap.layer_rates(); tap.clear()
        return n_correct / n_total, rates, r_in / max(nb, 1)

    per_epoch_stats = []
    best_e2e_acc, best_epoch = -1.0, -1
    best_state = None
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss, total_correct, total_n = 0.0, 0, 0
        rate_sum, rate_n = 0.0, 0

        for imgs, labs in train_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            B = imgs.size(0)
            x_seq = to_seq(imgs)

            optimizer.zero_grad()
            tap.clear()
            logits, layer_logits = predict(x_seq)
            if layer_logits is None:
                loss = criterion(logits, labs)
            else:
                # one local loss per layer, averaged over the timesteps it is
                # applied at; layers are decoupled, so the sum trains each one
                # on its own objective
                loss = sum(torch.stack([criterion(lg, labs) for lg in ll]).mean()
                           for ll in layer_logits)
            mean_rate = tap.mean_rate()
            if rate_reg > 0:
                loss = loss + rate_reg * mean_rate
            loss.backward()
            if GRAD_CLIP > 0:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            total_loss    += loss.item() * B
            total_correct += (logits.argmax(1) == labs).sum().item()
            total_n       += B
            rate_sum += float(mean_rate); rate_n += 1

        scheduler.step()

        train_loss = total_loss / total_n
        train_acc  = total_correct / total_n

        st = {'epoch': epoch + 1, 'train_acc': train_acc, 'train_loss': train_loss,
              'test_acc_e2e': float('nan'), 'fr_train': rate_sum / max(rate_n, 1)}
        if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
            epoch_e2e_acc, _, _ = eval_e2e()
            st['test_acc_e2e'] = epoch_e2e_acc
            if rev1:
                tr_r, tr_l = build_representation(train_loader, model, encoder_flat,
                                                  encoder_conv, device, **_kw)
                te_r, te_l = build_representation(test_loader, model, encoder_flat,
                                                  encoder_conv, device, **_kw)
                st['test_acc_repr'] = float(_readout().fit(tr_r, tr_l).score(te_r, te_l))
                st['val_acc'] = _val_score(tr_r, tr_l, seed)

            if epoch_e2e_acc > best_e2e_acc:
                best_e2e_acc = epoch_e2e_acc
                best_epoch   = epoch + 1
                if not rev1:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            log.info(f'[{dataset} {method} s={seed}] ep {epoch+1}/{epochs} '
                     f'loss={train_loss:.4f} train={train_acc:.4f} '
                     f'test_e2e={epoch_e2e_acc:.4f} best={best_e2e_acc:.4f} '
                     f'rate={st["fr_train"]:.3f}')
        per_epoch_stats.append(st)

    # ── Restore best checkpoint (legacy protocol only) ───────────────────────
    if best_state is not None and not rev1:
        model.load_state_dict(best_state)
        log.info(f'[{dataset} {method} s={seed}] Restored best from epoch {best_epoch}')

    # ── Final evaluation ──────────────────────────────────────────────────────
    final_e2e_acc, layer_rates, r_in = eval_e2e()
    tr_r, tr_l = build_representation(train_loader, model, encoder_flat, encoder_conv,
                                       device, **_kw)
    te_r, te_l = build_representation(test_loader,  model, encoder_flat, encoder_conv,
                                       device, **_kw)
    clf = _readout(); clf.fit(tr_r, tr_l)
    final_repr_acc = float(clf.score(te_r, te_l))

    report = full_representation_report(tr_r, tr_l, te_r, te_l)
    # Use e2e as the canonical `test_accuracy` so comparison tables are consistent
    report['test_accuracy']      = final_e2e_acc
    report['test_acc_e2e']       = final_e2e_acc
    report['test_acc_repr']      = final_repr_acc
    report['best_accuracy']      = best_e2e_acc
    report['best_epoch']         = best_epoch
    report['sop_energy']         = synaptic_operations(te_r, fan_in=input_dim)
    report['train_time_s']       = time.time() - t_start
    report['protocol']           = protocol
    report['sop_inputs']         = {'r_in': r_in, 'layer_rates': layer_rates, 'T': T}
    if rev1:
        ck = [s for s in per_epoch_stats if s.get('val_acc') is not None]
        if ck:
            sel = max(ck, key=lambda s: s['val_acc'])
            report['acc_val_selected_repr'] = sel['test_acc_repr']
            report['acc_val_selected_e2e'] = sel['test_acc_e2e']
            report['val_selected_epoch'] = sel['epoch']
    report.update({
        'experiment': experiment, 'arch': arch, 'dataset': dataset,
        'seed': seed, 'n_epochs': epochs, 'hidden_size': H,
        'condition': 'sg' + (f'@{tag}' if tag else ''), 'method': method,
        'batch_size': batch_size, 'lr': lr, 'kwta': kwta, 'rate_reg': rate_reg,
        'local': local, 'tag': tag,
        'per_epoch_stats': per_epoch_stats,
    })

    run_id = f'{method}_{dataset}_s{seed}'
    write_shard(experiment, run_id, report)
    log.info(f'Saved: {run_id} e2e={final_e2e_acc:.4f} '
             f'repr={final_repr_acc:.4f} eff_rank={report["effective_rank"]:.1f} '
             f'rates={layer_rates}')
    return report


def main():
    parser = argparse.ArgumentParser(description='Exp7: Surrogate Gradient SNN')
    parser.add_argument('--arch', required=True,
                        choices=['fc', 'conv_local_64', 'conv_local_128', 'conv2_local'])
    parser.add_argument('--dataset', required=True,
                        choices=['mnist', 'cifar', 'nmnist', 'nmnist_shuf',
                                 'nmnist_static', 'cifar10dvs', 'dvsgesture'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 777])
    parser.add_argument('--epochs', type=int, default=EPOCHS_SG)
    parser.add_argument('--experiment', default=EXPERIMENT)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--kwta', action='store_true',
                        help='forward k-winner-take-all in every LIF layer (k as in the STDP arm)')
    parser.add_argument('--rate-reg', type=float, default=0.0,
                        help='weight of the firing-rate penalty added to the loss')
    parser.add_argument('--local', default='off', choices=['off', 'online', 'bptt'],
                        help='supervised layer-local learning with fixed random readouts')
    parser.add_argument('--protocol', default='legacy', choices=['legacy', 'rev1'])
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY)
    parser.add_argument('--tag', default='', help='variant name used in run ids')
    parser.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args()

    from paper_experiments.exp6_unified.results_io import shards_dir
    for seed in args.seeds:
        method = f'sg_{args.arch}' + (f'@{args.tag}' if args.tag else '')
        if args.skip_existing and (shards_dir(args.experiment)
                                   / f'{method}_{args.dataset}_s{seed}.json').exists():
            log.info(f'skip existing: {method} {args.dataset} s={seed}')
            continue
        run_one(dataset=args.dataset, arch=args.arch, seed=seed,
                epochs=args.epochs, experiment=args.experiment,
                batch_size=args.batch_size, lr=args.lr, kwta=args.kwta,
                rate_reg=args.rate_reg, local=args.local, protocol=args.protocol,
                eval_every=args.eval_every, tag=args.tag)


if __name__ == '__main__':
    main()
