"""
Tables and figures for the revised manuscript (NEUCOM-D-26-17351, rev1).
=======================================================================
Reads the rev1_* shards (same loaders and statistics as analyze.py) and writes

    paper_experiments/report/rev1/tables_<metric>.tex     LaTeX tables
    paper_experiments/report/rev1/figures/*.pdf|png       figures
    paper_experiments/report/rev1/numbers_<metric>.json   every number quoted

Table / figure names follow the labels of the submitted manuscript where an
asset replaces one (tab:decomp, tab:signflip, tab:depth, tab:sg, tab:hybrid,
tab:allmech, fig:localglobal, fig:allmech, fig:scaling, fig:energy); new assets
carry new labels (tab:reward, tab:ladder, tab:kwta, tab:sops, tab:event,
tab:batch, tab:ratereg, fig:repair, fig:reward, fig:ladder).

Headline metric: final-epoch weights (--metric final). The same tables with the
validation-selected checkpoint (--metric val) go to the supplement.

    python paper_experiments/rev1/paper_assets.py [--metric final|val]
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402

OUT = os.path.join(HERE, '..', 'report', 'rev1')
FIG = os.path.join(OUT, 'figures')

# Reference categorical palette (validated, slots 1-3) + a neutral for references.
C_STDP, C_SG, C_3, C_REF = '#257de0', '#f47230', '#00b894', '#8c8c8c'
INK, INK2 = '#191919', '#666666'

DS = ['cifar', 'mnist', 'nmnist']
DSN = {'cifar': 'CIFAR-10', 'mnist': 'MNIST', 'nmnist': 'N-MNIST', 'cifar10dvs': 'CIFAR10-DVS',
       'nmnist_shuf': 'N-MNIST, bins shuffled', 'nmnist_static': 'N-MNIST, rate frames'}
PANELS = [('cifar', a) for a in ['fc', 'conv', 'conv2', 'conv_local', 'conv_local_128', 'conv_local_256']] + \
         [('mnist', a) for a in ['fc', 'conv', 'conv2', 'conv_local', 'conv_local_128']] + \
         [('nmnist', a) for a in ['fc', 'conv', 'conv2', 'conv_local']]
ARCHN = {'fc': 'FC-400', 'conv': 'Conv1-64', 'conv2': 'Conv2-256', 'conv_local': 'Local-64',
         'conv_local_128': 'Local-128', 'conv_local_256': 'Local-256',
         'conv_local_avgupd': 'Local-64-avgupdate', 'conv_local_wta': 'Local-64-wta',
         'conv_local_64': 'Local-64', 'conv2_local': '2L-Conv', 'local2_conv_sim': '2L-conv-sim',
         'local2_conv_seq': '2L-conv-seq', 'local2_conv_w_sim': '2L-conv wide (sim)',
         'local2_conv_w_seq': '2L-conv wide (seq)', 'local3_seq': '3L-seq',
         'local2_fc_s_sim': '2L-fc-s (sim)', 'local2_fc_s_seq': '2L-fc-s (seq)',
         'local2_fc_m_sim': '2L-fc-m (sim)', 'local2_fc_m_seq': '2L-fc-m (seq)'}
ADDITIVE = ['ip', 'thresh', 'l2', 'sleep', 'rstdp', 'rstdp_neg', 'triplet', 'hetero', 'structural',
            'bcm', 'hetero+rstdp', 'hetero+structural', 'rstdp+structural', 'hetero+rstdp+structural']
SUBTRACTIVE = ['noli', 'nonorm', 'nowta', 'batchmean', 'additive', 'noltd', 'naive']
NOOP = {'nowta': 'baseline', 'structural': 'baseline', 'hetero+structural': 'hetero',
        'rstdp+structural': 'rstdp', 'hetero+rstdp+structural': 'hetero+rstdp'}
LOCAL = ('conv_local', 'conv_local_128', 'conv_local_256')
CELL = [('global', 'averaged', 'on', 'conv', 'baseline'), ('global', 'averaged', 'off', 'conv', 'nowta'),
        ('local', 'averaged', 'on', 'conv_local_avgupd', 'baseline'),
        ('local', 'averaged', 'off', 'conv_local_avgupd', 'nowta'),
        ('local', 'local', 'on', 'conv_local_wta', 'baseline'), ('local', 'local', 'off', 'conv_local', 'baseline')]


# ── data ─────────────────────────────────────────────────────────────────────
class Data:
    def __init__(self, metric):
        self.m = metric
        self.stdp = defaultdict(list)          # (ds, arch, cond) -> [acc %]
        self.stdp_r = defaultdict(list)        # (ds, arch, cond) -> [shard]
        for r in A.load('rev1_stdp'):
            if 'acc_final' not in r and not r.get('random_init'):
                continue
            v = A.acc(r, metric)
            if v is not None:
                k = (r['dataset'], r['arch'], r['condition'])
                self.stdp[k].append(v); self.stdp_r[k].append(r)
        for (d, ar, c) in list(self.stdp):                 # exact no-ops, not re-run
            if ar in LOCAL and c in NOOP.values():
                for child, parent in NOOP.items():
                    if parent == c and (d, ar, child) not in self.stdp:
                        self.stdp[(d, ar, child)] = self.stdp[(d, ar, c)]
                        self.stdp_r[(d, ar, child)] = self.stdp_r[(d, ar, c)]
        self.sg = defaultdict(list); self.sg_r = defaultdict(list)
        for r in A.load('rev1_sg'):
            v = A.acc(r, metric)
            if v is not None:
                k = (r['dataset'], r['arch'], r.get('tag') or 'plain')
                self.sg[k].append(v); self.sg_r[k].append(r)
        self.hyb = defaultdict(list); self.hyb_r = defaultdict(list)
        for r in A.load('rev1_hybrid'):
            v = A.acc(r, metric)
            if v is not None:
                self.hyb[r['dataset']].append(v); self.hyb_r[r['dataset']].append(r)
        self.ev = defaultdict(list); self.ev_r = defaultdict(list)
        for r in A.load('rev1_event'):
            v = A.acc(r, metric)
            if v is not None:
                key = 'SG' if 'test_acc_repr' in r else r['condition']
                self.ev[(r['dataset'], r['arch'], key)].append(v); self.ev_r[(r['dataset'], r['arch'], key)].append(r)
        self.b256 = defaultdict(list)
        for r in A.load('rev1_stdp_bs256'):
            v = A.acc(r, metric)
            if v is not None:
                self.b256[(r['dataset'], r['arch'], r['condition'])].append(v)

    def e2e(self, k):
        return [100 * r['test_acc_e2e'] for r in self.sg_r.get(k, [])]


def mean(x):
    return float(np.mean(x)) if len(x) else float('nan')


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def cell(x, bold=False, digits=1):
    """mean ± s.d. in the manuscript's LaTeX style."""
    if not len(x):
        return '---'
    m = f'{mean(x):.{digits}f}'
    m = f'\\mathbf{{{m}}}' if bold else m
    return f'${m}{{\\scriptstyle\\,\\pm{sd(x):.1f}}}$' if len(x) > 1 else f'${m}$'


def dcell(a, b, ci=True):
    """Δ = mean(a) − mean(b) with bootstrap 95% CI; '~' marks an interval containing zero."""
    if not len(a) or not len(b):
        return '---'
    d = A.diff(a, b)
    if not ci or d['lo'] != d['lo']:
        return f'${d["d"]:+.1f}$'
    z = '^{\\sim}' if d['lo'] <= 0 <= d['hi'] else ''
    return f'${d["d"]:+.1f}{z}$'


def rate_of(rr, top=True):
    """Mean firing rate of the representation layer (top) over runs."""
    v = []
    for r in rr:
        lr = (r.get('sop_inputs') or {}).get('layer_rates') or {}
        if lr:
            ks = sorted(lr, key=lambda k: (k in ('lif',), k))
            v.append(lr[ks[-1]] if top else lr[ks[0]])
    return mean(v)


def sci(x):
    m, e = f'{x:.1e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def sop_of(rr):
    s = [A.sops(r) for r in rr]
    s = [x for x in s if x]
    return {k: mean([x[k] for x in s]) for k in ('first', 'later', 'readout', 'total', 'out_spikes')} if s else None


# ── tables ───────────────────────────────────────────────────────────────────
SUFFIX = ''          # '-val' for the supplement copies (set in main)
TABLE_FILES = {}     # label -> LaTeX source, also written one file per table


def tab(label, caption, colspec, header, rows, small=True, star=False, fit=False):
    env = 'table*' if star else 'table'
    label = label + SUFFIX
    if SUFFIX:   # supplement copy: same table, validation-selected checkpoint instead of the final epoch
        caption = caption.replace('final-epoch weights', 'checkpoint selected on a held-out 10\\% of the training set')
        caption = '\\emph{(Validation-selected checkpoints.)} ' + caption
    out = [f'\\begin{{{env}}}[t]', '\\revtable', f'\\caption{{{caption}}}', f'\\label{{{label}}}', '\\centering']
    if small:
        out.append('\\small')
    if fit:      # wide tables: scale to the text width, as the submitted Table 12 did
        out.append('\\resizebox{\\textwidth}{!}{%')
    out += [f'\\begin{{tabular}}{{{colspec}}}', '\\hline', header + ' \\\\', '\\hline']
    for r in rows:
        out.append(r if r in ('\\hline',) or r.startswith('\\multicolumn') and r.endswith('\\\\') else r + ' \\\\')
    out += ['\\hline', '\\end{tabular}' + ('}' if fit else ''), f'\\end{{{env}}}', '']
    src = '\n'.join(out)
    TABLE_FILES[label] = src
    return src


def t_decomp(D, N):
    g = {d: {c[:3]: D.stdp.get((d, c[3], c[4]), []) for c in CELL} for d in DS}
    rnd = {d: D.stdp.get((d, 'conv_local', 'random'), []) for d in DS}
    rnd_g = {d: D.stdp.get((d, 'conv', 'random'), []) for d in DS}
    rows = []
    for f1, f2, f3, *_ in CELL:
        best = {d: max(g[d], key=lambda k: mean(g[d][k])) for d in DS}
        rows.append(f'{f1} & {f2} & {f3} & ' + ' & '.join(cell(g[d][(f1, f2, f3)], best[d] == (f1, f2, f3)) for d in DS))
    rows.append('\\hline')
    rows.append('\\multicolumn{3}{l}{frozen random weights, global forward} & ' + ' & '.join(cell(rnd_g[d]) for d in DS))
    rows.append('\\multicolumn{3}{l}{frozen random weights, per-location forward} & ' + ' & '.join(cell(rnd[d]) for d in DS))
    rows.append('\\hline')
    eff = {}
    for name, a, b in [('forward (F1), WTA off', ('local', 'averaged', 'off'), ('global', 'averaged', 'off')),
                       ('forward (F1), WTA on', ('local', 'averaged', 'on'), ('global', 'averaged', 'on')),
                       ('update (F2), WTA off', ('local', 'local', 'off'), ('local', 'averaged', 'off')),
                       ('update (F2), WTA on', ('local', 'local', 'on'), ('local', 'averaged', 'on'))]:
        rows.append(f'\\multicolumn{{3}}{{l}}{{\\emph{{{name}}}}} & ' + ' & '.join(dcell(g[d][a], g[d][b]) for d in DS))
        eff[name] = {d: A.diff(g[d][a], g[d][b]) for d in DS}
    ia = {}
    for d in DS:
        q = [g[d][('local', 'local', 'on')], g[d][('local', 'averaged', 'on')],
             g[d][('local', 'local', 'off')], g[d][('local', 'averaged', 'off')]]
        ia[d] = mean(q[0]) - mean(q[1]) - mean(q[2]) + mean(q[3])
    rows.append('\\multicolumn{3}{l}{\\emph{interaction F2$\\times$F3}} & ' + ' & '.join(f'${ia[d]:+.1f}$' for d in DS))
    N['decomp'] = {'effects': eff, 'interaction': ia,
                   'cells': {d: {'/'.join(k): [mean(v), sd(v)] for k, v in g[d].items()} for d in DS},
                   'random_local': {d: mean(rnd[d]) for d in DS}, 'random_global': {d: mean(rnd_g[d]) for d in DS}}
    cap = ('Factorial decomposition of the global/local gap (five seeds, final-epoch weights, '
           'mean\\,$\\pm$\\,s.d.). Rows differ by one factor at a time: where the spatial average sits '
           'relative to the spiking nonlinearity (\\emph{forward}, F1), whether eligibility traces are per '
           'location (\\emph{update}, F2), and whether the learning-side winner-take-all gates potentiation '
           '(\\emph{WTA}, F3). The global forward with a per-location update is identical to the averaged '
           'update (Section~\\ref{sec:arch}) and is not a separate cell. Frozen random weights: the same '
           'network and readout without any plasticity. Effects are differences of means; '
           '$^{\\sim}$ marks a 95\\% bootstrap interval that contains zero.')
    return tab('tab:decomp', cap, 'l l l c c c', 'Forward (F1) & Update (F2) & WTA (F3) & CIFAR-10 & MNIST & N-MNIST', rows)


def t_signflip(D, N):
    rows = []
    out = {}
    for c, name in [('rstdp', 'rstdp'), ('hetero', 'hetero'), ('bcm', 'bcm'),
                    ('batchmean', '\\texttt{batchmean} removal'), ('l2', 'l2')]:
        r = []
        for d in ['mnist', 'cifar']:
            a, b = D.stdp.get((d, 'conv_local', c), []), D.stdp.get((d, 'conv_local', 'baseline'), [])
            r.append(dcell(a, b)); out.setdefault(c, {})[d] = A.diff(a, b)
        rows.append(f'{name} & ' + ' & '.join(r))
    rows.append('\\hline')
    r = []
    for d in ['mnist', 'cifar']:
        r.append(dcell(D.stdp[(d, 'conv_local', 'baseline')], D.stdp[(d, 'conv_local', 'random')]))
    rows.append('baseline $-$ frozen random weights & ' + ' & '.join(r))
    N['signflip'] = out
    cap = ('Local-64 mechanism effect ($\\Delta$ accuracy versus the baseline, percentage points, five seeds, '
           'final-epoch weights): MNIST versus CIFAR-10. The last row is the baseline relative to the same '
           'network with frozen random weights: on MNIST, plain STDP ends below its own initialisation, and '
           'the mechanisms that help there bring it back towards that level (Section~\\ref{sec:reversal}). '
           '$^{\\sim}$: 95\\% interval contains zero.')
    return tab('tab:signflip', cap, 'l c c', 'Mechanism & MNIST & CIFAR-10', rows, small=False)


def t_depth(D, N):
    one = D.stdp[('cifar', 'conv_local', 'baseline')]
    rows = [f'1L local-64 (STDP) & {cell(one, True)} & --- & ---']
    for ar, c, name in [('local2_conv_sim', 'baseline', '2L-conv-sim'), ('local2_conv_seq', 'baseline', '2L-conv-seq'),
                        ('local2_conv_w_sim', 'baseline', '2L-conv wide'),
                        ('local2_conv_w_sim', 'hetero', '2L-conv wide $+$ \\texttt{hetero}'),
                        ('local3_seq', 'baseline', '3L-seq'), ('local2_fc_m_seq', 'baseline', '2L-fc (best)')]:
        x = D.stdp.get(('cifar', ar, c), [])
        if ar == 'local2_fc_m_seq':          # best of the four 2L-fc variants
            cands = {a: D.stdp.get(('cifar', a, 'baseline'), []) for a in
                     ['local2_fc_s_sim', 'local2_fc_s_seq', 'local2_fc_m_sim', 'local2_fc_m_seq']}
            x = max(cands.values(), key=mean)
        m = D.stdp.get(('mnist', ar, c), []) if ar in ('local2_conv_sim', 'local2_conv_seq') else []
        rows.append(f'{name} & {cell(x)} & {dcell(x, one)} & '
                    + (f'{cell(m)} ({dcell(m, D.stdp[("mnist", "conv_local", "baseline")], False)})' if m else '---'))
    rows.append('\\hline')
    for t, name in [('local-online', 'supervised layer-local, 1L $\\to$ 2L'), ('local-bptt', 'supervised layer-local (BPTT within layer), 1L $\\to$ 2L')]:
        a1, a2 = D.sg.get(('cifar', 'conv_local_64', t), []), D.sg.get(('cifar', 'conv2_local', t), [])
        m1, m2 = D.sg.get(('mnist', 'conv_local_64', t), []), D.sg.get(('mnist', 'conv2_local', t), [])
        rows.append(f'{name} & {cell(a1)} $\\to$ {cell(a2)} & {dcell(a2, a1)} & {cell(m1)} $\\to$ {cell(m2)}')
    a1, a2 = D.sg[('cifar', 'conv_local_64', 'plain')], D.sg[('cifar', 'conv2_local', 'plain')]
    rows.append(f'surrogate gradient (end-to-end), 1L $\\to$ 2L & {cell(a1)} $\\to$ {cell(a2)} & {dcell(a2, a1)} & '
                f'{cell(D.sg[("mnist", "conv_local_64", "plain")])} $\\to$ {cell(D.sg[("mnist", "conv2_local", "plain")])}')
    N['depth'] = {'stdp_1l': mean(one), 'stdp_2l_sim': mean(D.stdp[('cifar', 'local2_conv_sim', 'baseline')]),
                  'mnist_stdp_1l': mean(D.stdp[('mnist', 'conv_local', 'baseline')]),
                  'mnist_stdp_2l_sim': mean(D.stdp[('mnist', 'local2_conv_sim', 'baseline')]),
                  'local_online': {d: [mean(D.sg[(d, 'conv_local_64', 'local-online')]),
                                       mean(D.sg[(d, 'conv2_local', 'local-online')])] for d in ['cifar', 'mnist']},
                  'local_bptt': {d: [mean(D.sg[(d, 'conv_local_64', 'local-bptt')]),
                                     mean(D.sg[(d, 'conv2_local', 'local-bptt')])] for d in ['cifar', 'mnist']}}
    cap = ('Depth. Multi-layer local STDP on CIFAR-10 (baseline condition unless noted; ``wide\'\' = 128 and '
           '256 filters) against the single layer, with MNIST where it was run; below, the supervised '
           'layer-local rule (each layer trained by its own loss through a fixed random readout, no gradient '
           'between layers) and end-to-end SG, each from one to two layers. Frozen readout, five seeds, '
           'final-epoch weights.')
    return tab('tab:depth', cap, 'l c c c', 'Configuration & CIFAR-10 & vs.\\ 1L & MNIST (vs.\\ 1L)', rows)


SG_TWIN = [('fc', 'fc', 'FC-400'), ('conv_local_64', 'conv_local', 'Local-64'),
           ('conv_local_128', 'conv_local_128', 'Local-128'), ('conv2_local', 'local2_conv_sim', '2L-Conv')]


def t_sg(D, N):
    rows = []; out = {}
    for d in DS:
        for sa, ta, name in SG_TWIN:
            k = (d, sa, 'plain')
            if k not in D.sg:
                continue
            st = D.stdp.get((d, ta, 'baseline'), [])
            rnd = D.stdp.get((d, ta, 'random'), [])
            e2e = D.e2e(k)
            rows.append(f'{name} & {DSN[d]} & {cell(e2e)} & {cell(D.sg[k])} & {cell(st)} & {cell(rnd)} & '
                        f'{dcell(e2e, st)} & {dcell(D.sg[k], st)}')
            out[f'{d}/{sa}'] = dict(e2e=mean(e2e), repr=mean(D.sg[k]), stdp=mean(st), random=mean(rnd))
    N['sg'] = out
    cap = ('SG versus STDP, all architectures and datasets (five seeds, final-epoch weights). \\emph{SG e2e} '
           'is the SG model\'s own end-to-end trained linear head; \\emph{SG repr} is logistic regression on '
           'the frozen SG representation, the protocol used for STDP and hence the fair comparison. '
           '\\emph{Random} is the STDP network with frozen random weights. Both rules are trained for 50 '
           'epochs; STDP at batch size 2048 on static data (256 on N-MNIST), SG at 256 (controls in '
           'Table~\\ref{tab:batch}). $\\Delta$ columns are versus STDP.')
    return tab('tab:sg', cap, 'l l c c c c c c', 'Arch & Data & SG e2e & SG repr & STDP & Random & $\\Delta$e2e & $\\Delta$repr', rows, star=True, fit=True)


def t_hybrid(D, N):
    rows = []
    for d in ['cifar', 'nmnist']:
        st1 = D.stdp.get((d, 'conv_local', 'baseline'), [])
        st2 = D.stdp.get((d, 'local2_conv_sim', 'baseline'), [])
        sgp = D.sg.get((d, 'conv2_local', 'plain'), [])
        hy = D.hyb.get(d, [])
        hy_e2e = [100 * r['test_acc_e2e'] for r in D.hyb_r.get(d, [])]
        s_h, s_s = sop_of(D.hyb_r.get(d, [])), sop_of(D.sg_r.get((d, 'conv2_local', 'plain'), []))
        rr = D.hyb_r.get(d, [])
        l1 = mean([sorted(r['sop_inputs']['layer_rates'].items())[0][1] for r in rr]) if rr else float('nan')
        rows.append(f'\\multicolumn{{3}}{{l}}{{\\emph{{{DSN[d]}}}}} \\\\')
        if st2:
            rows.append(f'2-layer STDP (stacked) & {cell(st2)} & ---')
        rows.append(f'1-layer STDP (Local-64) & {cell(st1)} & ---')
        rows.append(f'\\textbf{{Hybrid (frozen Local-STDP $+$ SG)}} & {cell(hy, True)} & '
                    f'{s_h["total"] / s_s["total"]:.2f}$\\times$')
        rows.append(f'SG from scratch (2-layer) & {cell(sgp)} & 1.00$\\times$')
        N.setdefault('hybrid', {})[d] = dict(hybrid=mean(hy), sg=mean(sgp), stdp1=mean(st1), stdp2=mean(st2),
                                             sop_ratio=s_h['total'] / s_s['total'], first_layer_rate=l1)
    cap = ('Hybrid (frozen Local-STDP first layer $+$ SG second layer) versus pure STDP and pure SG (five '
           'seeds, final-epoch weights). The frozen logistic-regression readout is the common metric (STDP '
           'has no end-to-end head). The last column is the network synaptic-operation count relative to the '
           '2-layer SG model (Section~\\ref{sec:temporal_coding}). The hybrid lies above both single-layer and stacked '
           'STDP but below SG, and it does not reduce the synaptic-operation count.')
    return tab('tab:hybrid', cap, 'l c c', 'Model & Frozen readout & SOP vs.\\ SG', rows)


def t_allmech(D, N):
    cols = PANELS
    head = 'Condition & ' + ' & '.join(f'\\rotatebox{{90}}{{{DSN[d]} {ARCHN[a]}}}' for d, a in cols)
    rows = ['\\emph{baseline} (abs.\\ \\%) & ' + ' & '.join(f'${mean(D.stdp[(d, a, "baseline")]):.1f}$' for d, a in cols),
            '\\emph{random weights} (abs.\\ \\%) & ' + ' & '.join(f'${mean(D.stdp.get((d, a, "random"), [])):.1f}$' for d, a in cols),
            '\\hline']
    out = {}
    for arm in (SUBTRACTIVE, ADDITIVE):
        for c in arm:
            r = []
            base_p = {}
            for d, a in cols:
                x, b = D.stdp.get((d, a, c), []), D.stdp[(d, a, 'baseline')]
                if not x:
                    r.append('---'); continue
                dd = A.diff(x, b)
                out.setdefault(c, {})[f'{d}/{a}'] = dd
                sup = ('\\sim' if dd['lo'] <= 0 <= dd['hi'] else '') + \
                      ('\\dagger' if a in LOCAL and c in NOOP else '')
                r.append(f'${dd["d"]:+.1f}' + (f'^{{{sup}}}' if sup else '') + '$')
            rows.append(f'\\texttt{{{c.replace("_", chr(92) + "_")}}} & ' + ' & '.join(r))
        rows.append('\\hline')
    rows = rows[:-1]
    N['allmech'] = out
    cap = ('Full mechanism ablation across all architectures and datasets (five seeds, final-epoch weights): '
           'change in accuracy relative to each panel\'s baseline ($\\Delta$ percentage points). The first two '
           'rows give the absolute baseline and the same network with frozen random weights. Upper block: '
           'subtractive arm (removals); lower block: additive arm. $^{\\sim}$: 95\\% bootstrap interval '
           'contains zero. $^{\\dagger}$: exact no-op on the per-location families (the learning-side gate is not '
           'part of them and structural regrowth never fires), filled from the parent condition.')
    return tab('tab:allmech', cap, 'l' + 'c' * len(cols), head, rows, star=True, fit=True)


REWARD_PANELS = [('mnist', 'conv_local'), ('mnist', 'conv_local_128'), ('mnist', 'fc'),
                 ('cifar', 'conv_local'), ('cifar', 'conv_local_128'), ('cifar', 'conv_local_256'),
                 ('nmnist', 'conv_local'), ('nmnist', 'fc')]


def reliability(rr):
    v = [np.nanmean([s.get('reward_reliability', np.nan) for s in r['per_epoch_stats']]) for r in rr]
    return float(np.nanmean(v)) if v else float('nan')


def t_reward(D, N):
    rows = []; out = {}
    for d, a in REWARD_PANELS:
        b, rnd = D.stdp[(d, a, 'baseline')], D.stdp.get((d, a, 'random'), [])
        it = D.stdp[(d, a, 'rstdp')]
        sh, on = D.stdp.get((d, a, 'rstdp@shuffle'), []), D.stdp.get((d, a, 'rstdp@ones'), [])
        rows.append(f'{DSN[d]} & {ARCHN[a]} & {reliability(D.stdp_r[(d, a, "rstdp")]):.2f} & {cell(b)} & '
                    f'{cell(rnd)} & {dcell(it, b)} & {dcell(sh, it)} & {dcell(on, it)}')
        out[f'{d}/{a}'] = dict(reliability=reliability(D.stdp_r[(d, a, 'rstdp')]), baseline=mean(b), random=mean(rnd),
                               gain=A.diff(it, b), shuffle_vs_intact=A.diff(sh, it), ones_vs_intact=A.diff(on, it))
    rows.append('\\hline')
    it = D.stdp[('mnist', 'conv_local', 'rstdp')]
    fl = ' & '.join(f'{dcell(D.stdp.get(("mnist", "conv_local", f"rstdp@flip{p:g}"), []), it)}' for p in (0.1, 0.25, 0.5))
    rows.append(f'\\multicolumn{{5}}{{l}}{{MNIST Local-64, reward flipped with $p=0.1 / 0.25 / 0.5$ (vs.\\ intact)}} & \\multicolumn{{3}}{{c}}{{{fl.replace(" & ", " / ")}}}')
    out['flip'] = {p: A.diff(D.stdp.get(('mnist', 'conv_local', f'rstdp@flip{p:g}'), []), it) for p in (0.1, 0.25, 0.5)}
    N['reward'] = out
    cap = ('Is the R-STDP effect carried by the reward? \\emph{Reliability} is the fraction of training samples '
           'the snapshot classifier rewards as correct. \\emph{Gain} is R-STDP minus the baseline. The last two '
           'columns compare R-STDP with the same rule when rewards are permuted within the minibatch '
           '(\\emph{shuffled}: the reward rate is kept, its relation to the sample destroyed) or set to 1 for '
           'every sample (\\emph{constant}: no reward information at all). Five seeds, final-epoch weights; '
           '$^{\\sim}$: 95\\% interval contains zero.')
    return tab('tab:reward', cap, 'l l c c c c c c',
               'Data & Arch & Reliability & Baseline & Random & Gain & Shuffled $-$ intact & Constant $-$ intact', rows, star=True, fit=True)


def t_ladder(D, N):
    rows = []; out = {}
    for d in ['cifar', 'mnist']:
        for sa, ta, name in SG_TWIN:
            st = D.stdp.get((d, ta, 'baseline'), [])
            rs = D.stdp.get((d, ta, 'rstdp'), []) if sa != 'conv2_local' else []
            lo = D.sg.get((d, sa, 'local-online'), [])
            sg = D.sg.get((d, sa, 'plain'), [])
            gap = mean(sg) - mean(st)
            share = (mean(lo) - mean(st)) / gap if gap else float('nan')
            rows.append(f'{DSN[d]} & {name} & {cell(st)} & {cell(rs)} & {cell(lo)} & {cell(sg)} & {100 * share:.0f}\\%')
            out[f'{d}/{sa}'] = dict(stdp=mean(st), rstdp=mean(rs), local_sup=mean(lo), sg=mean(sg), share_closed=share)
    N['ladder'] = out
    cap = ('From unsupervised local learning to end-to-end backpropagation (frozen readout, five seeds, '
           'final-epoch weights). R-STDP: local rule with a label-derived scalar; supervised layer-local: each '
           'layer trained by its own loss through a fixed random readout, no gradient between layers; SG: '
           'end-to-end surrogate gradient. The last column is the share of the STDP--SG gap closed by the '
           'supervised layer-local rule.')
    return tab('tab:ladder', cap, 'l l c c c c c',
               'Data & Arch & STDP & R-STDP & Supervised local & SG & Gap closed', rows)


def t_kwta(D, N):
    rows = []; out = {}
    for d in ['cifar', 'mnist']:
        for sa, ta, name in SG_TWIN:
            st = D.stdp_r.get((d, ta, 'baseline'), [])
            s_st = sop_of(st)
            r = [f'{DSN[d]} & {name} & {cell(D.stdp.get((d, ta, "baseline"), []))} ({rate_of(st):.3f})']
            for t in ['plain', 'kwta']:
                rr = D.sg_r.get((d, sa, t), [])
                s = sop_of(rr)
                r.append(f'{cell(D.sg.get((d, sa, t), []))} ({rate_of(rr):.3f}) & {s["total"] / s_st["total"]:.2f}$\\times$')
                out.setdefault(f'{d}/{sa}', {})[t] = dict(acc=mean(D.sg.get((d, sa, t), [])), rate=rate_of(rr),
                                                         sop_ratio=s['total'] / s_st['total'],
                                                         out_spike_ratio=s['out_spikes'] / s_st['out_spikes'])
            out[f'{d}/{sa}']['stdp'] = dict(acc=mean(D.stdp.get((d, ta, 'baseline'), [])), rate=rate_of(st))
            if ta in ('fc', 'conv_local', 'conv_local_128'):
                nl = D.stdp_r.get((d, ta, 'noli'), [])
                s_n = sop_of(nl)
                r.append(f'{cell(D.stdp.get((d, ta, "noli"), []))} ({rate_of(nl):.3f}) & {s_n["total"] / s_st["total"]:.2f}$\\times$')
                out[f'{d}/{sa}']['noli'] = dict(acc=mean(D.stdp.get((d, ta, 'noli'), [])), rate=rate_of(nl),
                                                sop_ratio=s_n['total'] / s_st['total'])
            else:
                r.append('--- & ---')
            rows.append(' & '.join(r))
    N['kwta'] = out
    cap = ('Where the sparse code comes from. Accuracy (top-layer firing rate) and network synaptic-operation '
           'count relative to STDP, for STDP, SG, SG with the same $k$-winner-take-all in its forward pass '
           '($k=M/10$; $M/4$ in the first layer of the 2-layer model, as in STDP) and STDP without lateral '
           'inhibition (\\texttt{noli}). Five seeds, final-epoch weights.')
    return tab('tab:kwta', cap, 'l l c c c c c c c',
               'Data & Arch & STDP (rate) & SG (rate) & SOP & SG $k$-WTA (rate) & SOP & STDP \\texttt{noli} (rate) & SOP',
               rows, star=True, fit=True)


def t_sops(D, N):
    rows = []; out = {}
    for d in DS:
        for sa, ta, name in SG_TWIN:
            st, sg = sop_of(D.stdp_r.get((d, ta, 'baseline'), [])), sop_of(D.sg_r.get((d, sa, 'plain'), []))
            if not st or not sg:
                continue
            rows.append(f'{DSN[d]} & {name} & {sg["out_spikes"] / st["out_spikes"]:.2f}$\\times$ & '
                        f'{sci(st["first"])} & {sci(st["later"] + st["readout"])} & {sci(sg["later"] + sg["readout"])} & '
                        f'{sci(st["total"])} & {sci(sg["total"])} & {sg["total"] / st["total"]:.2f}$\\times$')
            out[f'{d}/{sa}'] = dict(out_ratio=sg['out_spikes'] / st['out_spikes'], net_ratio=sg['total'] / st['total'],
                                    first=st['first'], stdp_total=st['total'], sg_total=sg['total'])
    N['sops'] = out
    cap = ('Synaptic operations (SOP) per sample, counted per layer: one presynaptic spike arriving at one '
           'synapse, $\\mathrm{SOP}_\\ell=T\\,L_\\ell M_\\ell K_\\ell\\,r^{\\mathrm{pre}}_\\ell$, summed over '
           'layers and the readout. The first layer is driven by the input encoding and is identical for both '
           'rules on the same architecture. \\emph{Output ratio}: spikes leaving the representation layer, SG '
           'over STDP. \\emph{Later}: every further layer plus the readout. Five seeds.')
    return tab('tab:sops', cap, 'l l c c c c c c c',
               'Data & Arch & Output ratio & First (both) & Later, STDP & Later, SG & Total, STDP & Total, SG & Net ratio',
               rows, star=True, fit=True)


def t_event(D, N):
    rows = []; out = {}
    sets = [('nmnist', D.stdp), ('nmnist_shuf', D.ev), ('nmnist_static', D.ev), ('cifar10dvs', D.ev)]
    for d, src in sets:
        g = {c[:3]: src.get((d, c[3], c[4]), []) for c in CELL}
        f1 = A.diff(g[('local', 'averaged', 'off')], g[('global', 'averaged', 'off')])
        f2o = A.diff(g[('local', 'local', 'off')], g[('local', 'averaged', 'off')])
        f2n = A.diff(g[('local', 'local', 'on')], g[('local', 'averaged', 'on')])
        st = g[('local', 'local', 'off')]
        rnd = src.get((d, 'conv_local', 'random'), [])
        sgk = (d, 'conv_local_64', 'SG') if src is D.ev else (d, 'conv_local_64', 'plain')
        sg = (D.ev if src is D.ev else D.sg).get(sgk, [])
        z = lambda x: f'${x["d"]:+.1f}' + ('^{\\sim}' if x['lo'] <= 0 <= x['hi'] else '') + '$'
        rows.append(f'{DSN[d]} & {z(f1)} & {z(f2o)} & {z(f2n)} & {cell(st)} & {cell(rnd)} & {cell(sg)}')
        out[d] = dict(F1_off=f1, F2_off=f2o, F2_on=f2n, stdp=mean(st), random=mean(rnd), sg=mean(sg))
    N['event'] = out
    cap = ('Event data. Decomposition effects (percentage points) on N-MNIST, on two N-MNIST controls that '
           'remove temporal structure (time bins shuffled within each sample, spike counts kept; sample '
           'collapsed to per-pixel rates and re-drawn as frames), and on CIFAR10-DVS; with Local-64 STDP, '
           'the same network with frozen random weights, and Local-64 SG. Five seeds, final-epoch weights; '
           '$^{\\sim}$: 95\\% interval contains zero.')
    return tab('tab:event', cap, 'l c c c c c c',
               'Data & F1 (WTA off) & F2 (WTA off) & F2 (WTA on) & STDP Local-64 & Random & SG Local-64', rows, star=True, fit=True)


def t_deadsat(D, N):
    rows = []
    for d, a in [(dd, aa) for dd, aa in PANELS if dd in ('cifar', 'mnist')]:
        r = [f'{DSN[d]} & {ARCHN[a]}']
        for c in ['baseline', 'nonorm', 'naive']:
            rr = D.stdp_r.get((d, a, c), [])
            dead = mean([x.get('fr_dead_frac', np.nan) for x in rr]) * 100
            sat = mean([x.get('fr_saturated_frac', np.nan) for x in rr]) * 100
            r.append(f'{dead:.0f} & {sat:.0f}')
        rows.append(' & '.join(r))
    cap = ('Dead (mean rate $<10^{-4}$) and saturated (mean rate $>0.5$) neurons, in \\% of the '
           'representation layer, for the baseline and two removals (five seeds).')
    return tab('tab:deadsat', cap, 'l l c c c c c c',
               'Data & Arch & \\multicolumn{2}{c}{baseline} & \\multicolumn{2}{c}{\\texttt{nonorm}} & '
               '\\multicolumn{2}{c}{\\texttt{naive}} \\\\\n & & dead & sat. & dead & sat. & dead & sat.', rows)


def t_batch(D, N):
    rows = []; out = {}
    for d in ['cifar', 'mnist']:
        for c in ['baseline', 'additive', 'batchmean', 'bcm', 'hetero', 'ip', 'l2', 'rstdp']:
            a, b = D.b256.get((d, 'conv_local', c), []), D.stdp.get((d, 'conv_local', c), [])
            rows.append(f'STDP Local-64, \\texttt{{{c.replace("_", chr(92) + "_")}}} & {DSN[d]} & {cell(b)} & {cell(a)} & {dcell(a, b)}')
            out[f'stdp/{d}/{c}'] = A.diff(a, b)
    rows.append('\\hline')
    for d in ['cifar', 'mnist']:
        for sa, _, name in SG_TWIN:
            a, b = D.sg.get((d, sa, 'bs2048'), []), D.sg.get((d, sa, 'plain'), [])
            rows.append(f'SG {name} & {DSN[d]} & {cell(a)} & {cell(b)} & {dcell(b, a)}')
            out[f'sg/{d}/{sa}'] = A.diff(a, b)
    N['batch'] = out
    cap = ('Batch-size control. Each rule at its own batch size and at the other rule\'s: STDP '
           'at 2048 (main runs, five seeds) and 256 (three seeds); SG at 2048 (three seeds) and 256 (main runs, '
           'five seeds). $\\Delta$ = batch 256 minus batch 2048. 50 epochs, final-epoch weights.')
    return tab('tab:batch', cap, 'l l c c c', 'Model & Data & Batch 2048 & Batch 256 & $\\Delta$', rows)


def t_ratereg(D, N):
    rows = []
    for sa, _, name in SG_TWIN:
        if sa == 'conv_local_128':
            continue
        for t in ['plain', 'rr0.3', 'rr1', 'rr3', 'rr10']:
            rr = D.sg_r.get(('cifar', sa, t), [])
            if rr:
                pen = '$\\lambda=' + t[2:] + '$' if t != 'plain' else 'none'
                rows.append(f'{name} & {pen} & '
                            f'{cell(D.sg[("cifar", sa, t)])} & {rate_of(rr):.3f}')
    cap = ('Surrogate gradient with a firing-rate penalty $\\lambda$ on CIFAR-10 (supplement; three seeds). '
           'For the convolutional models every $\\lambda\\geq1$ (and every $\\lambda$ for the 2-layer model) '
           'silences the network; only the fully-connected model gives an accuracy--rate curve.')
    return tab('tab:ratereg', cap, 'l l c c', 'Model & Penalty & Accuracy & Top-layer rate', rows)


# ── compact tables for the streamlined manuscript (revision 1, final layout) ──
def t_decompc(D, N):
    """Six cells x four datasets (three static/event + CIFAR10-DVS), effects below."""
    sets = [('cifar', D.stdp), ('mnist', D.stdp), ('nmnist', D.stdp), ('cifar10dvs', D.ev)]
    g = {d: {c[:3]: src.get((d, c[3], c[4]), []) for c in CELL} for d, src in sets}
    rows = []
    for f1, f2, f3, *_ in CELL:
        best = {d: max(g[d], key=lambda k: mean(g[d][k])) for d, _ in sets}
        rows.append(f'{f1} & {f2} & {f3} & ' + ' & '.join(cell(g[d][(f1, f2, f3)], best[d] == (f1, f2, f3)) for d, _ in sets))
    rows.append('\\hline')
    rows.append('\\multicolumn{3}{l}{frozen random weights, global forward} & ' +
                ' & '.join(cell(src.get((d, 'conv', 'random'), [])) for d, src in sets))
    rows.append('\\multicolumn{3}{l}{frozen random weights, per-location forward} & ' +
                ' & '.join(cell(src.get((d, 'conv_local', 'random'), [])) for d, src in sets))
    rows.append('\\hline')
    for name, a, b in [('F1, WTA off', ('local', 'averaged', 'off'), ('global', 'averaged', 'off')),
                       ('F1, WTA on', ('local', 'averaged', 'on'), ('global', 'averaged', 'on')),
                       ('F2, WTA off', ('local', 'local', 'off'), ('local', 'averaged', 'off')),
                       ('F2, WTA on', ('local', 'local', 'on'), ('local', 'averaged', 'on'))]:
        rows.append(f'\\multicolumn{{3}}{{l}}{{\\emph{{{name}}}}} & ' + ' & '.join(dcell(g[d][a], g[d][b]) for d, _ in sets))
    cap = ('Factorial decomposition of the global/local gap: accuracy of the six distinct cells '
           '(mean\\,$\\pm$\\,s.d., five seeds) and the effects of the forward ordering (F1) and of the '
           'update locality (F2) with the learning-side winner-take-all (F3) off and on. Bold: best cell per '
           'dataset. $^{\\sim}$: 95\\% bootstrap interval contains zero.')
    return tab('tab:decompc', cap, 'l l l c c c c',
               'Forward & Update & WTA & CIFAR-10 & MNIST & N-MNIST & CIFAR10-DVS', rows, fit=True)


def t_depthc(D, N):
    one_c, one_m = D.stdp[('cifar', 'conv_local', 'baseline')], D.stdp[('mnist', 'conv_local', 'baseline')]
    rows = [f'1 layer, Local-64 & {cell(one_c, True)} & {cell(one_m)}']
    fc = {a: D.stdp.get(('cifar', a, 'baseline'), []) for a in
          ['local2_fc_s_sim', 'local2_fc_s_seq', 'local2_fc_m_sim', 'local2_fc_m_seq']}
    for name, c_, m_ in [('2 layers, conv (simultaneous)', D.stdp[('cifar', 'local2_conv_sim', 'baseline')], D.stdp.get(('mnist', 'local2_conv_sim', 'baseline'), [])),
                         ('2 layers, conv (sequential)', D.stdp[('cifar', 'local2_conv_seq', 'baseline')], D.stdp.get(('mnist', 'local2_conv_seq', 'baseline'), [])),
                         ('2 layers, conv, wide', D.stdp[('cifar', 'local2_conv_w_sim', 'baseline')], []),
                         ('2 layers, conv, wide $+$ \\texttt{hetero}', D.stdp[('cifar', 'local2_conv_w_sim', 'hetero')], []),
                         ('2 layers, conv $+$ FC (best)', max(fc.values(), key=mean), []),
                         ('3 layers (sequential)', D.stdp[('cifar', 'local3_seq', 'baseline')], [])]:
        rows.append(f'{name} & {cell(c_)} & {cell(m_) if m_ else "---"}')
    cap = ('Layer-wise STDP at depth (baseline condition unless noted; five seeds). ``Wide\'\': 128 and 256 '
           'filters. The supervised layer-local rule and SG at one and two layers are in Table~\\ref{tab:learning}.')
    return tab('tab:depthc', cap, 'l c c', 'STDP configuration & CIFAR-10 & MNIST', rows, small=True)


def t_learning(D, N):
    """From unsupervised STDP to end-to-end SG, with random weights, per architecture."""
    rows = []
    for d in ['cifar', 'mnist', 'nmnist']:
        for sa, ta, name in SG_TWIN:
            sg = D.sg.get((d, sa, 'plain'), [])
            st = D.stdp.get((d, ta, 'baseline'), [])
            if not sg or not st:
                continue
            rnd = D.stdp.get((d, ta, 'random'), [])
            rs = D.stdp.get((d, ta, 'rstdp'), []) if sa != 'conv2_local' else []
            lo = D.sg.get((d, sa, 'local-online'), [])
            e2e = D.e2e((d, sa, 'plain'))
            gap = mean(sg) - mean(st)
            frac = (mean(lo) - mean(st)) / gap if lo and gap else None
            share = '---' if frac is None else ('all' if frac >= 1 else f'{100 * frac:.0f}\\%')
            rows.append(f'{DSN[d]} & {name} & {cell(rnd)} & {cell(st)} & {cell(rs)} & {cell(lo)} & '
                        f'{cell(sg)} & {cell(e2e)} & {share}')
    for sa, ta, name in [('conv_local_64', 'conv_local', 'Local-64'), ('conv2_local', None, '2L-Conv')]:
        sgk = D.ev.get(('cifar10dvs', sa, 'SG'), [])
        e2e = [100 * r['test_acc_e2e'] for r in D.ev_r.get(('cifar10dvs', sa, 'SG'), [])]
        st = D.ev.get(('cifar10dvs', ta, 'baseline'), []) if ta else []
        rnd = D.ev.get(('cifar10dvs', ta, 'random'), []) if ta else []
        rows.append(f'CIFAR10-DVS & {name} & {cell(rnd)} & {cell(st)} & --- & --- & {cell(sgk)} & {cell(e2e)} & ---')
    cap = ('From unsupervised local learning to end-to-end backpropagation, all scored by the same frozen '
           'readout (five seeds). \\emph{Random}: frozen random weights. \\emph{R-STDP}: local rule with a '
           'label-derived reward. \\emph{Sup.\\ local}: each layer trained by its own loss through a fixed random '
           'readout, no gradient between layers. \\emph{SG own head}: the SG model\'s jointly trained output '
           'layer. \\emph{Closed}: share of the STDP--SG gap closed by the supervised local rule.')
    return tab('tab:learning', cap, 'l l c c c c c c c',
               'Data & Arch & Random & STDP & R-STDP & Sup.\\ local & SG & SG own head & Closed', rows, fit=True)


def t_sparsity(D, N):
    rows = []
    for d in ['cifar', 'mnist', 'nmnist']:
        for sa, ta, name in SG_TWIN:
            st = D.stdp_r.get((d, ta, 'baseline'), [])
            s_st = sop_of(st)
            if not st or not s_st or not D.sg_r.get((d, sa, 'plain')):
                continue
            r = [f'{DSN[d]} & {name} & {cell(D.stdp.get((d, ta, "baseline"), []))} & {rate_of(st):.3f}']
            for t in ['plain', 'kwta']:
                rr = D.sg_r.get((d, sa, t), [])
                s_ = sop_of(rr)
                r.append(f'{cell(D.sg.get((d, sa, t), []))} & {rate_of(rr):.3f} & {s_["total"] / s_st["total"]:.2f}'
                         if rr and s_ else '--- & --- & ---')
            rows.append(' & '.join(r))
    cap = ('Sparsity and synaptic operations. Accuracy, firing rate of the representation layer, and the '
           'network-level synaptic-operation count relative to STDP (Eq.~\\ref{eq:sop}), for STDP, SG, and SG with '
           'the forward $k$-winner-take-all of STDP ($k=M/10$; $M/4$ in the first of two layers). Five seeds.')
    return tab('tab:sparsity', cap, 'l l c c c c c c c c',
               'Data & Arch & \\multicolumn{2}{c}{STDP} & \\multicolumn{3}{c}{SG} & \\multicolumn{3}{c}{SG with $k$-WTA} \\\\\n'
               ' & & acc. & rate & acc. & rate & SOP & acc. & rate & SOP', rows, fit=True)


# ── figures ──────────────────────────────────────────────────────────────────
def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                         'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                         'axes.axisbelow': True, 'pdf.fonttype': 42, 'savefig.dpi': 300})
    return plt


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight')


def err(x):
    return 1.96 * sd(x) / np.sqrt(len(x)) if len(x) > 1 else 0


def f_decomp(D, plt):
    """fig:localglobal - six cells per dataset, random-weight reference as a dashed line."""
    fig, axs = plt.subplots(1, 4, figsize=(9.2, 2.4), sharey=False)
    labels = ['G\nA\non', 'G\nA\noff', 'L\nA\non', 'L\nA\noff', 'L\nL\non', 'L\nL\noff']
    for ax, (d, src) in zip(axs, [('cifar', D.stdp), ('mnist', D.stdp), ('nmnist', D.stdp), ('cifar10dvs', D.ev)]):
        v = [src.get((d, c[3], c[4]), []) for c in CELL]
        col = [C_REF, C_REF, C_3, C_3, C_STDP, C_STDP]
        ax.bar(range(6), [mean(x) for x in v], yerr=[err(x) for x in v], color=col, width=0.72,
               edgecolor='white', linewidth=1, error_kw=dict(lw=0.8, capsize=0, ecolor=INK))
        r = mean(src.get((d, 'conv_local', 'random'), []))
        ax.axhline(r, color=INK2, lw=1, ls='--', label='frozen random weights')
        ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_title(DSN[d]); ax.set_ylim(0, max(mean(x) for x in v + [[r]]) * 1.15)
        ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('Readout accuracy (%)')
    axs[0].legend(frameon=False, loc='upper left', fontsize=6.3)
    fig.text(0.5, -0.1, 'F1 forward (G = global, L = per-location) / F2 update (A = averaged, L = per-location) / F3 learning-side WTA',
             ha='center', fontsize=6.8, color=INK2)
    save(fig, 'rev1_decomposition'); plt.close(fig)


def f_allmech(D, plt):
    """fig:allmech - Local-64 CIFAR-10, Δ vs baseline with 95% CI, random-weight level marked."""
    d, a = 'cifar', 'conv_local'
    b = D.stdp[(d, a, 'baseline')]
    conds = [c for c in SUBTRACTIVE + ADDITIVE if c not in NOOP]
    dd = [A.diff(D.stdp[(d, a, c)], b) for c in conds]
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    y = np.arange(len(conds))[::-1]
    col = [C_SG if c in SUBTRACTIVE else C_STDP for c in conds]
    ax.barh(y, [x['d'] for x in dd], color=col, height=0.7, edgecolor='white', linewidth=1)
    ax.errorbar([x['d'] for x in dd], y, xerr=[[x['d'] - x['lo'] for x in dd], [x['hi'] - x['d'] for x in dd]],
                fmt='none', ecolor=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    r = mean(D.stdp[(d, a, 'random')]) - mean(b)
    ax.axvline(r, color=INK2, lw=1, ls='--'); ax.text(r + 0.3, -0.6, 'random weights', fontsize=6.3, color=INK2, ha='left', va='center')
    ax.set_yticks(y); ax.set_yticklabels(conds, fontsize=6.5)
    ax.set_xlabel('$\\Delta$ accuracy vs. baseline (pp)')
    ax.set_title(f'Local-64, CIFAR-10 (baseline {mean(b):.1f}%)')
    ax.grid(axis='y', visible=False)
    from matplotlib.patches import Patch
    ax.set_ylim(-1.2, len(conds) - 0.4)
    ax.legend(handles=[Patch(color=C_SG, label='removal (subtractive)'), Patch(color=C_STDP, label='addition (additive)')],
              loc='center left', frameon=False)
    save(fig, 'rev1_allmech_local64_cifar'); plt.close(fig)


def repair_points(D):
    pts = []
    for d, a in PANELS:
        b = mean(D.stdp[(d, a, 'baseline')]); r = mean(D.stdp[(d, a, 'random')])
        g = [mean(D.stdp[(d, a, c)]) - b for c in ADDITIVE if (d, a, c) in D.stdp and not (a in LOCAL and c in NOOP)]
        pts.append((d, a, b - r, max(g), float(np.median(g))))
    return pts


def f_repair(D, plt, N):
    """fig:repair - where the best mechanism ends relative to the random-weight network."""
    pts = repair_points(D)
    x = np.array([p[2] for p in pts]); yb = np.array([p[3] for p in pts])
    lvl = x + yb
    N['repair'] = dict(points=[dict(dataset=p[0], arch=p[1], base_minus_random=p[2], best_gain=p[3], median_gain=p[4]) for p in pts],
                       n_below_random=int((x < 0).sum()), n_reach_random=int(((x < 0) & (lvl >= -1)).sum()),
                       best_minus_random=[float(v) for v in lvl])
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    lim = [min(x.min(), lvl.min()) - 2, max(x.max(), lvl.max()) + 2]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls='--')
    ax.text(-28, -40, 'no gain over baseline', fontsize=6.3, color=INK2, ha='left')
    ax.axhline(0, color=INK, lw=0.6); ax.axvline(0, color=INK, lw=0.6)
    ax.text(lim[0] + 1, -1.2, 'random-weight level', fontsize=6.3, color=INK2, ha='left', va='top')
    mk = {'cifar': 'o', 'mnist': 's', 'nmnist': '^'}
    for d, cc in zip(DS, [C_STDP, C_SG, C_3]):
        sel = [i for i, p in enumerate(pts) if p[0] == d]
        ax.scatter(x[sel], lvl[sel], s=30, marker=mk[d], color=cc, edgecolor='white', linewidth=0.8, label=DSN[d], zorder=3)
    ax.set_xlabel('Baseline STDP $-$ random weights (pp)')
    ax.set_ylabel('Best mechanism $-$ random weights (pp)')
    ax.legend(frameon=False, fontsize=6.5, loc='lower right')
    save(fig, 'rev1_repair'); plt.close(fig)


def f_reward(D, plt):
    """fig:reward - R-STDP gain with intact, shuffled and constant rewards."""
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    w = 0.26
    for j, (mode, name, cc) in enumerate([('rstdp', 'intact reward', C_STDP), ('rstdp@shuffle', 'shuffled', C_SG),
                                          ('rstdp@ones', 'constant (no information)', C_3)]):
        g = [A.diff(D.stdp[(d, a, mode)], D.stdp[(d, a, 'baseline')]) for d, a in REWARD_PANELS]
        xs = np.arange(len(REWARD_PANELS)) + (j - 1) * w
        ax.bar(xs, [x['d'] for x in g], width=w, color=cc, label=name, edgecolor='white', linewidth=1)
        ax.errorbar(xs, [x['d'] for x in g], yerr=[[x['d'] - x['lo'] for x in g], [x['hi'] - x['d'] for x in g]],
                    fmt='none', ecolor=INK, lw=0.7)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(len(REWARD_PANELS)))
    ax.set_xticklabels([f'{DSN[d]}\n{ARCHN[a]}' for d, a in REWARD_PANELS], fontsize=6.5)
    ax.set_ylabel('R-STDP gain over baseline (pp)'); ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, ncol=3, loc='upper left')
    save(fig, 'rev1_reward_controls'); plt.close(fig)


def f_ladder(D, plt):
    """fig:ladder - one vs two layers for STDP, supervised layer-local and SG (CIFAR-10, MNIST)."""
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.3))
    for ax, d in zip(axs, ['cifar', 'mnist']):
        series = [('STDP', D.stdp[(d, 'conv_local', 'baseline')], D.stdp[(d, 'local2_conv_sim', 'baseline')], C_STDP),
                  ('supervised layer-local', D.sg[(d, 'conv_local_64', 'local-online')], D.sg[(d, 'conv2_local', 'local-online')], C_3),
                  ('SG (end-to-end)', D.sg[(d, 'conv_local_64', 'plain')], D.sg[(d, 'conv2_local', 'plain')], C_SG)]
        ends = sorted(((mean(b), name) for name, a, b, cc in series))
        ypos, last = {}, -1e9
        allv = [mean(x) for _, a, b, _ in series for x in (a, b)]
        span = max(allv) - min(allv)
        for v, name in ends:                       # push labels apart by at least 6% of the range
            last = max(v, last + 0.075 * span); ypos[name] = last
        for name, a, b, cc in series:
            ax.errorbar([1, 2], [mean(a), mean(b)], yerr=[err(a), err(b)], color=cc, lw=2, marker='o', ms=5,
                        mec='white', mew=1, capsize=0, label=name)
            ax.text(2.06, ypos[name], f'{mean(b):.1f}', fontsize=6.5, va='center', color=INK)
        ax.set_xticks([1, 2]); ax.set_xticklabels(['1 layer', '2 layers']); ax.set_xlim(0.8, 2.35)
        ax.set_title(DSN[d]); ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('Readout accuracy (%)')
    axs[0].legend(frameon=False, loc='lower left', fontsize=6.3)
    save(fig, 'rev1_depth_ladder'); plt.close(fig)


def f_energy(D, plt):
    """fig:energy replacement - accuracy against network SOP per sample, CIFAR-10 and MNIST."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    mk = {'fc': 'o', 'conv_local_64': 's', 'conv_local_128': 'D', 'conv2_local': '^'}
    for ax, d in zip(axs, ['cifar', 'mnist']):
        for sa, ta, name in SG_TWIN:
            pts = [('STDP', D.stdp_r.get((d, ta, 'baseline'), []), D.stdp.get((d, ta, 'baseline'), []), C_STDP),
                   ('SG', D.sg_r.get((d, sa, 'plain'), []), D.sg.get((d, sa, 'plain'), []), C_SG),
                   ('SG $k$-WTA', D.sg_r.get((d, sa, 'kwta'), []), D.sg.get((d, sa, 'kwta'), []), C_3)]
            xy = []
            for lab, rr, acc_, cc in pts:
                s = sop_of(rr)
                if s:
                    xy.append((s['total'], mean(acc_)))
                    ax.scatter(s['total'], mean(acc_), color=cc, marker=mk[sa], s=30, edgecolor='white', linewidth=0.8, zorder=3)
            ax.annotate(name, xy[0], xytext=(4, -9), textcoords='offset points', fontsize=6, color=INK2)
        ax.set_xscale('log'); ax.set_title(DSN[d]); ax.set_xlabel('Synaptic operations per sample (network)')
    axs[0].set_ylabel('Readout accuracy (%)')
    from matplotlib.lines import Line2D
    axs[1].legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=l) for c, l in
                           [(C_STDP, 'STDP'), (C_SG, 'SG'), (C_3, 'SG with $k$-WTA')]], frameon=False, loc='lower right')
    save(fig, 'rev1_energy'); plt.close(fig)


def f_convergence(D, plt):
    """Learning curves (supplement): readout accuracy against epoch, STDP and SG."""
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, d in zip(axs, DS):
        for rr, key, col, lab in [(D.stdp_r.get((d, 'conv_local', 'baseline'), []), 'test_acc', C_STDP, 'STDP Local-64'),
                                  (D.sg_r.get((d, 'conv_local_64', 'plain'), []), 'test_acc_repr', C_SG, 'SG Local-64'),
                                  (D.sg_r.get((d, 'conv2_local', 'plain'), []), 'test_acc_repr', C_3, 'SG two-layer')]:
            cur = defaultdict(list)
            for r in rr:
                for st in r.get('per_epoch_stats', []):
                    v = st.get(key)
                    if v is not None and v == v:
                        cur[st['epoch']].append(100 * v)
            if cur:
                ep = sorted(cur)
                ax.plot(ep, [mean(cur[e]) for e in ep], color=col, lw=2, marker='o', ms=3, label=lab)
        ax.set_title(DSN[d]); ax.set_xlabel('Epoch')
    axs[0].set_ylabel('Readout accuracy (%)')
    axs[0].legend(frameon=False, fontsize=6.3)
    save(fig, 'rev1_convergence'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metric', default='final', choices=['final', 'val', 'best'])
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = '' if a.metric == 'final' else '-' + a.metric
    D = Data(a.metric)
    N = {'metric': a.metric}
    parts = [f'% Generated by paper_experiments/rev1/paper_assets.py --metric {a.metric}. Do not edit by hand.\n']
    for f in (t_decompc, t_depthc, t_learning, t_sparsity, t_deadsat, t_decomp, t_signflip, t_depth, t_sg, t_hybrid, t_reward, t_ladder, t_kwta, t_sops, t_event,
              t_allmech, t_batch, t_ratereg):
        parts.append(f(D, N))
    os.makedirs(OUT, exist_ok=True)
    parts.insert(1, '\\providecommand{\\revtable}{}\n')
    open(os.path.join(OUT, f'tables_{a.metric}.tex'), 'w').write('\n'.join(parts))
    tdir = os.path.join(OUT, f'tables_{a.metric}')
    os.makedirs(tdir, exist_ok=True)
    for lab, src in TABLE_FILES.items():
        name = lab.replace('tab:', '').replace('-', '_')
        open(os.path.join(tdir, f'{name}.tex'), 'w').write('\\providecommand{\\revtable}{}\n' + src)
    if not a.no_figures and a.metric == 'final':
        plt = setup_mpl()
        f_decomp(D, plt); f_allmech(D, plt); f_repair(D, plt, N); f_reward(D, plt); f_ladder(D, plt); f_energy(D, plt); f_convergence(D, plt)
    elif 'repair' not in N:
        pts = repair_points(D)
        N['repair'] = dict(best_minus_random=[float(p[2] + p[3]) for p in pts])
    json.dump(N, open(os.path.join(OUT, f'numbers_{a.metric}.json'), 'w'), indent=1, default=float)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
