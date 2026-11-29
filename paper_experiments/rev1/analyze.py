"""
Revision analysis (NEUCOM-D-26-17351).
======================================
Reads the rev1_* shards and writes results/rev1_report.md (+ .json) with every
table the response letter needs:

  1. mechanism ablation per panel, with the frozen-random-weight control
  2. factorial decomposition: all six distinct cells, main effects, interactions
  3. STDP vs SG and the supervision / budget / competition controls
  4. reward reliability and the reward-signal controls for R-STDP
  5. synaptic operations counted per layer
  6. convergence (accuracy against epoch)
  7. event data: temporal controls and the further DVS sets

Statistics. Runs of different conditions do not share anything but the seed
value, so conditions are compared as independent samples: the difference of
means comes with a percentile-bootstrap 95% interval (10 000 resamples, both
groups resampled) and a Welch t-test p-value, Holm-corrected within each
panel. A difference is flagged "~" (indistinguishable) when its interval
contains zero.

    python paper_experiments/rev1/analyze.py [--metric final|val|best]
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
DIMS = {'mnist': (1, 28), 'cifar': (3, 32), 'nmnist': (2, 34), 'nmnist_shuf': (2, 34),
        'nmnist_static': (2, 34), 'cifar10dvs': (2, 32), 'dvsgesture': (2, 32)}
NCLS = {'dvsgesture': 11}
RNG = np.random.RandomState(0)


def load(exp):
    out = []
    for f in glob.glob(os.path.join(RES, f'{exp}_shards', '*.json')):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def acc(r, metric):
    """Readout accuracy of one run under the chosen checkpoint rule, in %."""
    sg = 'test_acc_repr' in r
    if metric == 'final':
        v = r.get('test_acc_repr') if sg else r.get('acc_final', r.get('test_accuracy'))
    elif metric == 'val':
        v = r.get('acc_val_selected_repr') if sg else r.get('acc_val_selected')
        if v is None:                                   # random-init: single measurement
            v = r.get('test_acc_repr') if sg else r.get('test_accuracy')
    else:
        v = max([s.get('test_acc_repr', float('nan')) for s in r['per_epoch_stats']]
                + [r['test_acc_repr']]) if sg else r.get('acc_best_test', r.get('best_accuracy'))
    return None if v is None or v != v else 100.0 * v


def ms(x):
    x = np.asarray(x, float)
    return (f'{x.mean():.1f} ± {x.std(ddof=1):.1f} (n={len(x)})' if len(x) > 1
            else (f'{x[0]:.1f} (n=1)' if len(x) else '—'))


def diff(a, b):
    """mean(a) - mean(b), bootstrap 95% CI, Welch p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return dict(d=float(a.mean() - b.mean()) if len(a) and len(b) else float('nan'),
                    lo=float('nan'), hi=float('nan'), p=float('nan'))
    bs = (RNG.choice(a, (10000, len(a))).mean(1) - RNG.choice(b, (10000, len(b))).mean(1))
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return dict(d=float(a.mean() - b.mean()), lo=float(np.percentile(bs, 2.5)),
                hi=float(np.percentile(bs, 97.5)), p=float(p) if p == p else 1.0)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def fmt(d, p_adj=None):
    if d['d'] != d['d']:
        return '—'
    if d['lo'] != d['lo']:
        return f"{d['d']:+.1f}"
    flag = ' ~' if d['lo'] <= 0 <= d['hi'] else ''
    p = f", p={p_adj:.3f}" if p_adj is not None else ''
    return f"{d['d']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}{p}]{flag}"


# ── synaptic operations ──────────────────────────────────────────────────────
ARCH_LAYERS = {
    # 'g5' = global convolution: 5x5 synapses at every location, but the drive is
    # averaged over locations before the LIF, so the layer emits ONE spike vector
    # per image (exp6_unified/conv_snn_exp6.py).
    'fc': [('fc', 400)], 'conv': [('g5', 64)], 'conv_local': [('c5', 64)],
    'conv_local_avgupd': [('c5', 64)], 'conv_local_wta': [('c5', 64)],
    'conv_local_128': [('c5', 128)], 'conv_local_256': [('c5', 256)],
    'conv2': [('g5', 128), ('fcgap', 256)],
    'local2_fc_s_sim': [('c5', 64), ('fcgap', 256)], 'local2_fc_s_seq': [('c5', 64), ('fcgap', 256)],
    'local2_fc_m_sim': [('c5', 128), ('fcgap', 256)], 'local2_fc_m_seq': [('c5', 128), ('fcgap', 256)],
    'local2_conv_sim': [('c5', 64), ('c3', 128)], 'local2_conv_seq': [('c5', 64), ('c3', 128)],
    'local2_conv_w_sim': [('c5', 128), ('c3', 256)], 'local2_conv_w_seq': [('c5', 128), ('c3', 256)],
    'local3_seq': [('c5', 64), ('c3', 128), ('fcgap', 256)],
    'conv_local_64': [('c5', 64)], 'conv2_local': [('c5', 64), ('c3', 128)],
    'hybrid_local64_conv': [('c5', 64), ('c3', 128)],
}


def sops(r):
    """Synaptic operations per sample, counted per layer.

    A synaptic operation is one presynaptic spike arriving at one synapse. For
    a layer with L locations, M neurons per location and K synapses per neuron
    whose presynaptic units fire at rate r_pre per timestep,
        SOP_layer = T * L * M * K * r_pre.
    The first layer is driven by the input encoding (r_pre = r_in), so its
    count does not depend on what the layer learned. Every later layer, and
    the readout (fan-out = number of classes), is driven by the spikes the
    network itself emits - this is where a sparse code saves operations.
    """
    si = r.get('sop_inputs')
    arch = r.get('arch')
    if not si or arch not in ARCH_LAYERS or r.get('dataset') not in DIMS:
        return None
    C, H = DIMS[r['dataset']]
    T, r_pre = si['T'], si['r_in']
    names = sorted(si['layer_rates'], key=lambda k: (k in ('lif',), k))   # top layer 'lif' last
    rates = [si['layer_rates'][k] for k in names]
    layers = ARCH_LAYERS[arch]
    if len(rates) != len(layers):
        return None
    H1 = (H + 4 - 5) // 2 + 1
    L, m_prev, per_layer = 1, C * H * H, []
    for (kind, M), rate in zip(layers, rates):
        if kind == 'fc':
            n_syn, L = M * C * H * H, 1
        elif kind in ('c5', 'g5'):
            L = H1 * H1; n_syn = L * M * C * 25
        elif kind == 'c3':
            n_syn = L * M * m_prev * 9
        else:                                   # fully-connected on pooled spikes
            n_syn = L * m_prev * M
        per_layer.append(T * n_syn * r_pre)
        if kind in ('fcgap', 'g5'):
            L = 1
        r_pre, m_prev = rate, M
    n_out = T * L * m_prev * r_pre                       # spikes of the representation layer
    readout = n_out * NCLS.get(r['dataset'], 10)
    return dict(first=per_layer[0], later=sum(per_layer[1:]), readout=readout,
                total=sum(per_layer) + readout, out_spikes=n_out,
                rates=rates, r_in=si['r_in'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metric', default='final', choices=['final', 'val', 'best'])
    a = ap.parse_args()
    M = a.metric
    S = [r for r in load('rev1_stdp') if 'acc_final' in r or r.get('random_init')]
    G = load('rev1_sg')
    HYB = load('rev1_hybrid')
    EV = load('rev1_event')
    out, J = [], {}
    P = out.append
    P(f'# Revision results — headline metric: `{M}`\n')
    P('`final` = final-epoch weights (primary). `val` = checkpoint chosen on a held-out 10% '
      'of the training set. `best` = best test checkpoint (the rule the submitted numbers '
      'were produced with). `~` marks a difference whose 95% interval contains zero.\n')

    by = defaultdict(list)                      # (dataset, arch, condition) -> accuracies
    recs = defaultdict(list)
    for r in S:
        v = acc(r, M)
        if v is not None:
            by[(r['dataset'], r['arch'], r['condition'])].append(v)
            recs[(r['dataset'], r['arch'], r['condition'])].append(r)

    # Conditions that are exact no-ops on the per-location panels were not
    # re-run (make_tasks.NOOP_ON_LOCAL); they inherit their parent's runs.
    noop = {'nowta': 'baseline', 'structural': 'baseline', 'hetero+structural': 'hetero',
            'rstdp+structural': 'rstdp', 'hetero+rstdp+structural': 'hetero+rstdp'}
    for (d, ar, c) in list(by):
        if ar in ('conv_local', 'conv_local_128', 'conv_local_256'):
            for child, parent in noop.items():
                if c == parent and (d, ar, child) not in by:
                    by[(d, ar, child)] = by[(d, ar, c)]
                    recs[(d, ar, child)] = recs[(d, ar, c)]

    # 1 ── ablation ──────────────────────────────────────────────────────────
    P('## 1. Mechanism ablation (Δ accuracy vs the panel baseline, pp)\n')
    panels = sorted({(d, ar) for (d, ar, c) in by if c == 'baseline'})
    for d, ar in panels:
        base = by[(d, ar, 'baseline')]
        rnd = by.get((d, ar, 'random'), [])
        # reward-signal controls (cond@mode) belong to section 4; rows inherited from a
        # parent (exact no-ops, not re-run) are shown but kept out of the Holm family
        conds = sorted(c for (dd, aa, c) in by if (dd, aa) == (d, ar)
                       and c not in ('baseline', 'random') and '@' not in c)
        inherited = {c for c in conds if ar in ('conv_local', 'conv_local_128', 'conv_local_256')
                     and c in noop}
        ds_ = [diff(by[(d, ar, c)], base) for c in conds]
        own = [i for i, c in enumerate(conds) if c not in inherited]
        padj_own = holm([ds_[i]['p'] if ds_[i]['p'] == ds_[i]['p'] else 1.0 for i in own]) if own else []
        padj = [float('nan')] * len(conds)
        for i, pa in zip(own, padj_own):
            padj[i] = pa
        for i, c in enumerate(conds):                 # inherited row: parent's adjusted p
            if c in inherited and noop[c] in conds:
                padj[i] = padj[conds.index(noop[c])]
            elif c in inherited:                      # parent is the baseline itself
                padj[i] = 1.0
        P(f'### {d} / {ar}\n')
        P(f'baseline {ms(base)}; frozen random weights {ms(rnd)}; '
          f'baseline − random {fmt(diff(base, rnd)) if rnd else "—"}\n')
        if conds:
            P('| condition | accuracy | Δ vs baseline [95% CI, Holm p] | Δ vs random |')
            P('|---|---|---|---|')
            for c, x, pa in zip(conds, ds_, padj):
                P(f'| {c}{" (= " + noop[c] + ", not re-run)" if c in inherited else ""} | {ms(by[(d, ar, c)])} | {fmt(x, pa)} | '
                  f'{fmt(diff(by[(d, ar, c)], rnd)) if rnd else "—"} |')
            P('')
        J[f'ablation/{d}/{ar}'] = {c: dict(x, p_holm=float(pa)) for c, x, pa in zip(conds, ds_, padj)}

    # 2 ── decomposition ─────────────────────────────────────────────────────
    P('## 2. Factorial decomposition (F1 forward, F2 update, F3 learning-side WTA)\n')
    P('Global forward with a per-location update is identical to global forward with the '
      'averaged update (see `check_degenerate_cell.py`), so the design has six distinct cells.\n')
    cell = {('global', 'avg', 'on'): ('conv', 'baseline'), ('global', 'avg', 'off'): ('conv', 'nowta'),
            ('local', 'avg', 'on'): ('conv_local_avgupd', 'baseline'),
            ('local', 'avg', 'off'): ('conv_local_avgupd', 'nowta'),
            ('local', 'local', 'on'): ('conv_local_wta', 'baseline'),
            ('local', 'local', 'off'): ('conv_local', 'baseline')}

    EFF = {}                                   # dataset -> decomposition effects (for R3.8 summary)

    def decomp(src, datasets, title=''):
        for d in datasets:
            g = {k: src.get((d,) + v, []) for k, v in cell.items()}
            if not any(g.values()):
                continue
            EFF[d] = {
                'F1 (WTA off)': diff(g[('local', 'avg', 'off')], g[('global', 'avg', 'off')]),
                'F1 (WTA on)': diff(g[('local', 'avg', 'on')], g[('global', 'avg', 'on')]),
                'F2 (WTA off)': diff(g[('local', 'local', 'off')], g[('local', 'avg', 'off')]),
                'F2 (WTA on)': diff(g[('local', 'local', 'on')], g[('local', 'avg', 'on')])}
            P(f'### {d}{title}\n')
            P('| forward | update | WTA | accuracy |'); P('|---|---|---|---|')
            for k in cell:
                P(f'| {k[0]} | {k[1]} | {k[2]} | {ms(g[k])} |')
            P('')
            P('| effect | WTA off | WTA on |'); P('|---|---|---|')
            P(f"| F1: forward ordering (averaged update) | {fmt(diff(g[('local','avg','off')], g[('global','avg','off')]))} | "
              f"{fmt(diff(g[('local','avg','on')], g[('global','avg','on')]))} |")
            P(f"| F2: update locality (local forward) | {fmt(diff(g[('local','local','off')], g[('local','avg','off')]))} | "
              f"{fmt(diff(g[('local','local','on')], g[('local','avg','on')]))} |")
            P('')
            P('| effect of switching the WTA on | global/avg | local/avg | local/local |'); P('|---|---|---|---|')
            P('| F3 | ' + ' | '.join(fmt(diff(g[k + ('on',)], g[k + ('off',)]))
                                     for k in (('global', 'avg'), ('local', 'avg'), ('local', 'local'))) + ' |')
            q = [g[('local', 'local', 'on')], g[('local', 'avg', 'on')],
                 g[('local', 'local', 'off')], g[('local', 'avg', 'off')]]
            if all(len(x) > 1 for x in q):
                bs = sum(s * RNG.choice(x, (10000, len(x))).mean(1) for s, x in zip((1, -1, -1, 1), q))
                est = q[0] and (np.mean(q[0]) - np.mean(q[1]) - np.mean(q[2]) + np.mean(q[3]))
                P(f'\nF2 × F3 interaction (difference of the two F2 effects): {est:+.1f} '
                  f'[{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]\n')
    decomp(by, ['cifar', 'mnist', 'nmnist'])

    # 3 ── SG and controls ───────────────────────────────────────────────────
    P('## 3. STDP vs surrogate gradient, with supervision / budget / competition controls\n')
    P('All accuracies are the shared frozen readout on the representation. `rate` is the mean '
      'firing rate of each layer on the test set.\n')
    sgb = defaultdict(list); sgr = defaultdict(list)
    for r in G:
        v = acc(r, M)
        if v is not None:
            sgb[(r['dataset'], r['arch'], r.get('tag') or 'plain')].append(v)
            sgr[(r['dataset'], r['arch'], r.get('tag') or 'plain')].append(r)
    twin = {'fc': 'fc', 'conv_local_64': 'conv_local', 'conv_local_128': 'conv_local_128',
            'conv2_local': 'local2_conv_sim'}
    for d, ar in sorted({(d, ar) for (d, ar, t) in sgb}):
        st = by.get((d, twin[ar], 'baseline'), [])
        P(f'### {d} / {ar}  (STDP counterpart `{twin[ar]}`: {ms(st)})\n')
        P('| SG variant | readout acc | own head (e2e) | Δ vs STDP | Δ vs plain SG | rate per layer |')
        P('|---|---|---|---|---|---|')
        plain = sgb.get((d, ar, 'plain'), [])
        for t in sorted(t for (dd, aa, t) in sgb if (dd, aa) == (d, ar)):
            rr = sgr[(d, ar, t)]
            e2e = [100 * r['test_acc_e2e'] for r in rr]
            lr = defaultdict(list)
            for r in rr:
                for k, v in r['sop_inputs']['layer_rates'].items():
                    lr[k].append(v)
            rates = ', '.join(f'{np.mean(v):.3f}' for k, v in sorted(lr.items()))
            P(f'| {t} | {ms(sgb[(d, ar, t)])} | {ms(e2e)} | {fmt(diff(sgb[(d, ar, t)], st)) if st else "—"} | '
              f'{fmt(diff(sgb[(d, ar, t)], plain)) if t != "plain" and plain else "—"} | {rates} |')
        P('')
    hy = defaultdict(list)
    for r in HYB:
        hy[r['dataset']].append(100 * r['test_acc_repr'])
    for d, v in hy.items():
        P(f'Hybrid (frozen STDP layer + SG) on {d}: {ms(v)}\n')

    # 4 ── reward ────────────────────────────────────────────────────────────
    P('## 4. Reward-modulated STDP: reliability of the reward and reward controls\n')
    P('`reliability` = fraction of training samples the snapshot classifier rewards as correct '
      '(mean over the epochs in which a snapshot exists). `shuffle` permutes rewards within the '
      'minibatch; `ones` rewards every sample; `flipP` inverts each outcome with probability P. '
      'If the R-STDP gain came from reward information, `shuffle` and `ones` would lose it.\n')
    P('| dataset | arch | condition | accuracy | reliability | Δ vs baseline | Δ vs random | Δ vs intact reward |')
    P('|---|---|---|---|---|---|---|---|')
    for (d, ar, c) in sorted(k for k in by if k[2].startswith('rstdp') and '+' not in k[2]):
        rel = [np.nanmean([s.get('reward_reliability', np.nan) for s in r['per_epoch_stats']] or [np.nan])
               for r in recs[(d, ar, c)]]
        intact = by.get((d, ar, c.split('@')[0]), [])
        P(f"| {d} | {ar} | {c} | {ms(by[(d, ar, c)])} | {np.nanmean(rel):.3f} | "
          f"{fmt(diff(by[(d, ar, c)], by.get((d, ar, 'baseline'), [])))} | "
          f"{fmt(diff(by[(d, ar, c)], by.get((d, ar, 'random'), [])))} | "
          f"{fmt(diff(by[(d, ar, c)], intact)) if '@' in c else '—'} |")
    P('')
    P('### Update signal-to-noise ratio across minibatches (last epoch; effective update, after normalisation)\n')
    P('| dataset | arch | condition | SNR | mean pairwise cosine |'); P('|---|---|---|---|---|')
    for (d, ar, c) in sorted(recs):
        v = [r['per_epoch_stats'][-1].get('update_snr_eff') for r in recs[(d, ar, c)] if r.get('per_epoch_stats')]
        v = [x for x in v if x]
        if v and c in ('baseline', 'rstdp', 'rstdp_neg', 'hetero', 'bcm', 'hetero+rstdp', 'l2',
                       'batchmean', 'rstdp@shuffle', 'rstdp@ones'):
            P(f"| {d} | {ar} | {c} | {np.mean([x['snr'] for x in v]):.3f} | {np.mean([x['cos'] for x in v]):.3f} |")
    P('')

    # 5 ── SOPs ──────────────────────────────────────────────────────────────
    P('## 5. Synaptic operations per sample, counted per layer\n')
    P('`first` = operations of the first layer (driven by the input encoding, the same for both '
      'rules on the same architecture); `later` = operations of every further layer; `readout` = '
      'output spikes × number of classes.\n')
    P('| dataset | model | input rate | layer rates | output spikes | first | later | readout | total |')
    P('|---|---|---|---|---|---|---|---|---|')
    rows = []
    for (d, ar, c), rr in recs.items():
        if c == 'baseline':
            rows.append((d, f'STDP {ar}', rr))
    for (d, ar, t), rr in sgr.items():
        rows.append((d, f'SG {ar} [{t}]', rr))
    hyr = defaultdict(list)
    for r in HYB:
        hyr[r['dataset']].append(r)
    rows += [(d, 'hybrid', rr) for d, rr in hyr.items()]
    sop_tab = {}
    for d, name, rr in sorted(rows, key=lambda x: (x[0], x[1])):
        ss = [s for s in (sops(r) for r in rr) if s]
        if not ss:
            continue
        m = {k: float(np.mean([s[k] for s in ss])) for k in ('first', 'later', 'readout', 'total', 'out_spikes', 'r_in')}
        rates = np.mean([s['rates'] for s in ss], axis=0)
        sop_tab[(d, name)] = m
        P(f"| {d} | {name} | {m['r_in']:.3f} | {', '.join(f'{x:.3f}' for x in rates)} | {m['out_spikes']:.3g} | "
          f"{m['first']:.3g} | {m['later']:.3g} | {m['readout']:.3g} | {m['total']:.3g} |")
    P('')
    P('| dataset | matched pair | output-spike ratio SG/STDP | network SOP ratio SG/STDP |'); P('|---|---|---|---|')
    for (d, name), m in sorted(sop_tab.items()):
        if name.startswith('SG '):                 # every SG variant (plain, kwta, rr*, local-*, bs2048)
            ar = name.split()[1]
            s = sop_tab.get((d, f'STDP {twin[ar]}'))
            if s:
                P(f"| {d} | {name[3:]} vs STDP {twin[ar]} | {m['out_spikes'] / s['out_spikes']:.2f}× | {m['total'] / s['total']:.2f}× |")
        elif name == 'hybrid':                     # hybrid against the two-layer SG model
            s = sop_tab.get((d, 'SG conv2_local [plain]'))
            if s:
                P(f"| {d} | hybrid vs SG conv2_local [plain] (ratio hybrid/SG) | {m['out_spikes'] / s['out_spikes']:.2f}× | {m['total'] / s['total']:.2f}× |")
    P('')
    J['sops'] = {f'{d}/{n}': m for (d, n), m in sop_tab.items()}

    # 6 ── convergence ───────────────────────────────────────────────────────
    P('## 6. Convergence (readout test accuracy against epoch, mean over seeds)\n')
    P('Every rule is trained for the same number of epochs. STDP baseline:\n')
    cur = defaultdict(lambda: defaultdict(list))
    for (d, ar, c), rr in recs.items():
        if c != 'baseline':
            continue
        for r in rr:
            for s in r.get('per_epoch_stats', []):
                if s['test_acc'] == s['test_acc']:
                    cur[(d, ar)][s['epoch']].append(100 * s['test_acc'])
    for k, c in sorted(cur.items()):
        P(f"- STDP {k[0]}/{k[1]}: " + ', '.join(f'{e}: {np.mean(v):.1f}' for e, v in sorted(c.items())))
    P('\nSurrogate gradient (shared readout on the representation):\n')
    cur = defaultdict(lambda: defaultdict(list))
    for (d, ar, t), rr in sgr.items():
        for r in rr:
            for s in r.get('per_epoch_stats', []):
                if s.get('test_acc_repr') is not None:
                    cur[(d, ar, t)][s['epoch']].append(100 * s['test_acc_repr'])
    for k, c in sorted(cur.items()):
        P(f"- SG {k[0]}/{k[1]} [{k[2]}]: " + ', '.join(f'{e}: {np.mean(v):.1f}' for e, v in sorted(c.items())))
    b256 = defaultdict(list)                       # batch-size control (STDP main runs: 2048)
    for r in load('rev1_conv_bs256') + load('rev1_stdp_bs256'):
        v = acc(r, M)
        if v is not None:
            b256[(r['dataset'], r['arch'], r['condition'])].append(v)
    for k, v in sorted(b256.items()):
        P(f"\nSTDP at batch 256, {k[0]}/{k[1]}/{k[2]}: {ms(v)} "
          f"(batch 2048: {ms(by.get(k, []))})")
    P('')

    # 7 ── event data ────────────────────────────────────────────────────────
    P('## 7. Event data: temporal-structure controls and further DVS datasets\n')
    ev = defaultdict(list)
    for r in EV:
        v = acc(r, M)
        if v is not None:
            key = r['condition'] if 'test_acc_repr' not in r else 'SG'
            ev[(r['dataset'], r['arch'], key)].append(v)
    decomp(ev, sorted({k[0] for k in ev}))
    P('| dataset | arch | condition | accuracy |'); P('|---|---|---|---|')
    for k in sorted(ev):
        P(f'| {k[0]} | {k[1]} | {k[2]} | {ms(ev[k])} |')
    P('\n### Decomposition effects side by side (R3.8: does update locality need temporal structure?)\n')
    P('`nmnist` = intact event streams; `nmnist_shuf` = time bins shuffled within each sample '
      '(spike counts kept); `nmnist_static` = sample collapsed to rates and re-drawn as frames.\n')
    P('| dataset | F1 (WTA off) | F1 (WTA on) | F2 (WTA off) | F2 (WTA on) |'); P('|---|---|---|---|---|')
    for d in ['mnist', 'cifar', 'nmnist', 'nmnist_shuf', 'nmnist_static', 'cifar10dvs', 'dvsgesture']:
        if d in EFF:
            P(f'| {d} | ' + ' | '.join(fmt(EFF[d][k]) for k in
                                    ('F1 (WTA off)', 'F1 (WTA on)', 'F2 (WTA off)', 'F2 (WTA on)')) + ' |')
    J['decomposition'] = EFF

    md = os.path.join(RES, f'rev1_report_{M}.md')
    open(md, 'w').write('\n'.join(out) + '\n')
    json.dump(J, open(md.replace('.md', '.json'), 'w'), indent=1)
    print('wrote', md)


if __name__ == '__main__':
    main()
