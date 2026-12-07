#!/usr/bin/env python3
"""Operating-regime (tau x V_th) and inter-spike-interval figures for the revised manuscript.

Plots only; nothing is trained. Reads the existing shards
  results/exp10_regime_shards/*.json  (tau x V_th sweep, 3 seeds; STDP 25 epochs, SG 100, SG on N-MNIST 40)
  results/exp11_isi_shards/*.json     (spike trains, 50 steps x 32 CIFAR-10 test images, 3 seeds)
and writes to report/rev1/figures:
  rev1_regime_heat_{cifar,mnist,nmnist}    (a) STDP conv, (b) SG conv, (c) STDP FC, (d) SG FC
  rev1_regime_spikes_{cifar,mnist,nmnist}  (a) conv, (b) FC: accuracy vs inference spike count
  rev1_isi                                 (a) ISI distribution, (b) matched-rate control
Panels carry only a letter; titles and explanations are in the LaTeX captions.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
OUT = os.path.join(HERE, '..', 'report', 'rev1', 'figures')
C_STDP, C_SG, INK, INK2 = '#257de0', '#f47230', '#1a1a1a', '#5c5c5c'
TAUS = [2, 3, 5, 8, 12]
VTHS = [0.3, 0.5, 0.8, 1.2, 2.0]

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'pdf.fonttype': 42, 'savefig.dpi': 300})


def panel(ax, i):
    ax.set_title(f'({"abcd"[i]})', loc='left', fontweight='bold')


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{e}'), bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def load_regime():
    cells = defaultdict(lambda: defaultdict(lambda: {'acc': [], 'spk': []}))
    for f in glob.glob(os.path.join(RES, 'exp10_regime_shards', '*.json')):
        d = json.load(open(f))
        c = cells[(d['dataset'], d.get('arch', 'conv_local'), d['rule'])][(d['tau'], d['v_threshold'])]
        c['acc'].append(100 * d['accuracy']); c['spk'].append(d['spike_count'])
    return cells


def grid(cell):
    g = np.full((len(VTHS), len(TAUS)), np.nan)
    for (t, v), c in cell.items():
        g[VTHS.index(v), TAUS.index(t)] = np.mean(c['acc'])
    return g


def heatmaps(cells, ds):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.6), constrained_layout=True)
    for r, arch in enumerate(['conv_local', 'fc']):
        gs = [grid(cells[(ds, arch, rule)]) for rule in ('stdp', 'sg')]
        lo, hi = np.nanmin(gs), np.nanmax(gs)        # one colour scale per row: STDP and SG comparable
        for c, (rule, g) in enumerate(zip(('stdp', 'sg'), gs)):
            ax = axs[r, c]
            im = ax.imshow(g, origin='lower', cmap='viridis', vmin=lo, vmax=hi, aspect='auto')
            best = np.nanmax(g)
            for i in range(len(VTHS)):
                for j in range(len(TAUS)):
                    v = g[i, j]
                    dark = (v - lo) / (hi - lo + 1e-9) < 0.55
                    ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=9,
                            color='white' if dark else INK,
                            fontweight='bold' if v >= best - 5 else 'normal')   # bold = stable cell (within 5 pp of the rule's best)
            ax.set_xticks(range(len(TAUS))); ax.set_xticklabels([f'{t:g}' for t in TAUS])
            ax.set_yticks(range(len(VTHS))); ax.set_yticklabels([f'{v:g}' for v in VTHS])
            ax.set_xlabel(r'$\tau$ (steps)')
            if c == 0:
                ax.set_ylabel(r'$V_{th}$')
            for s in ax.spines.values():
                s.set_visible(False)
            panel(ax, 2 * r + c)
        cb = fig.colorbar(im, ax=list(axs[r]), shrink=0.9, pad=0.02)
        cb.set_label('Accuracy (%)')
    save(fig, f'rev1_regime_heat_{ds}')


def spikes(cells, ds):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    for i, arch in enumerate(['conv_local', 'fc']):
        ax = axs[i]
        for rule, col, mk, lab in [('stdp', C_STDP, 'o', 'STDP'), ('sg', C_SG, 's', 'SG')]:
            cell = cells[(ds, arch, rule)]
            x = np.array([np.mean(c['spk']) for c in cell.values()])
            y = np.array([np.mean(c['acc']) for c in cell.values()])
            ax.scatter(x, y, s=30, marker=mk, color=col, edgecolor='white', linewidth=0.6, alpha=0.9, label=lab, zorder=3)
            b = int(np.argmax(y))
            ax.scatter([x[b]], [y[b]], s=140, facecolors='none', edgecolors=col, linewidth=1.6, zorder=4)
        ax.set_xlabel('Inference spike count per sample')
        ax.grid(color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
        panel(ax, i)
    axs[0].set_ylabel('Accuracy (%)')
    axs[1].legend(frameon=False, loc='best')
    save(fig, f'rev1_regime_spikes_{ds}')


def isi():
    sh = [json.load(open(f)) for f in glob.glob(os.path.join(RES, 'exp11_isi_shards', 'isi_*_cifar_*.json'))]
    stdp = [d for d in sh if d['rule'] == 'stdp' and d.get('arch', 'conv_local') == 'conv_local']
    sg = [d for d in sh if d['rule'] == 'sg']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    # (a) pooled ISI distribution over the three seeds; SG at V_th = 1
    ax = axs[0]
    for lab, rr, col, mk in [('STDP', stdp, C_STDP, 'o'),
                             ('SG', [d for d in sg if abs(d.get('lif_vth', 1.0) - 1.0) < 1e-6], C_SG, 's')]:
        h = np.sum([np.array(d['isi_hist'], float) for d in rr], axis=0)
        p = h / h.sum()
        x = np.arange(len(p))
        ax.plot(x[1:], p[1:], color=col, lw=2, marker=mk, ms=3.5, label=lab)
    ax.set_xlim(0, 25)
    ax.set_xlabel('Inter-spike interval (steps)'); ax.set_ylabel('Probability')
    ax.grid(color='#e6e6e6', lw=0.5); ax.legend(frameon=False); panel(ax, 0)
    # (b) CV against firing rate: SG threshold sweep vs STDP (mean and s.d. over seeds)
    ax = axs[1]
    by = defaultdict(list)
    for d in sg:
        by[d.get('lif_vth', 1.0)].append(d)
    v = sorted(by)
    fr = [np.mean([100 * d['overall_fr'] for d in by[k]]) for k in v]
    cv = [np.mean([d['isi_cv'] for d in by[k]]) for k in v]
    ax.errorbar(fr, cv, xerr=[np.std([100 * d['overall_fr'] for d in by[k]]) for k in v],
                yerr=[np.std([d['isi_cv'] for d in by[k]]) for k in v],
                color=C_SG, lw=2, marker='s', ms=5, capsize=0, elinewidth=0.8, label=r'SG, $V_{th}$ = 1, 2, 3, 4')
    ax.errorbar([np.mean([100 * d['overall_fr'] for d in stdp])], [np.mean([d['isi_cv'] for d in stdp])],
                xerr=[np.std([100 * d['overall_fr'] for d in stdp])], yerr=[np.std([d['isi_cv'] for d in stdp])],
                color=C_STDP, marker='o', ms=7, ls='', capsize=0, elinewidth=0.8, label='STDP')
    ax.axhline(1.0, color=INK2, lw=0.8, ls=':')
    ax.set_xlabel('Mean firing rate (%)'); ax.set_ylabel('ISI coefficient of variation')
    ax.set_ylim(0, 1.4)
    ax.grid(color='#e6e6e6', lw=0.5); ax.legend(frameon=False, loc='center right'); panel(ax, 1)
    save(fig, 'rev1_isi')
    for lab, rr in [('stdp', stdp)] + [(f'sg vth={k}', by[k]) for k in v]:
        print(f'  {lab:12} n={len(rr)} fr={np.mean([100 * d["overall_fr"] for d in rr]):.2f}% '
              f'cv={np.mean([d["isi_cv"] for d in rr]):.2f}')


if __name__ == '__main__':
    cells = load_regime()
    for ds in ('cifar', 'mnist', 'nmnist'):
        heatmaps(cells, ds)
        spikes(cells, ds)
        for arch in ('conv_local', 'fc'):
            for rule in ('stdp', 'sg'):
                g = grid(cells[(ds, arch, rule)])
                print(f'  {ds:6} {arch:10} {rule:4} best={np.nanmax(g):.1f} '
                      f'stable={100 * np.mean(g >= np.nanmax(g) - 5):.0f}% '
                      f'spikes={np.mean([np.mean(c["spk"]) for c in cells[(ds, arch, rule)].values()]):.1f}')
    isi()
