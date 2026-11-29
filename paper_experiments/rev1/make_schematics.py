"""
Schematic figures added in revision 1 (reviewer 5, comments 5.2 and 5.3).
========================================================================
  rev1_design.pdf        overall experimental design: data -> architectures ->
                         learning rules and conditions -> shared frozen readout -> metrics
  rev1_architectures.pdf the architecture families of Section 3.2, the two
                         convolutional forward passes (Eqs. 1-2), factors F1-F3
                         and the two intermediate configurations

    python paper_experiments/rev1/make_schematics.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'report', 'rev1', 'figures')
INK, SUB = '#191919', '#555555'
C_STDP, C_SG, C_3, C_REF = '#257de0', '#f47230', '#00b894', '#8c8c8c'
LIGHT = {C_STDP: '#e3effc', C_SG: '#fde9de', C_3: '#dcf5ee', C_REF: '#eeeeee', INK: '#f5f5f5'}
plt.rcParams.update({'font.size': 7, 'font.family': 'sans-serif', 'pdf.fonttype': 42, 'savefig.dpi': 300})


def box(ax, x, y, w, h, title, lines=(), col=INK, tsize=7.2, lsize=6.2, align='left'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                                fc=LIGHT.get(col, '#f5f5f5'), ec=col, lw=1.0))
    ax.text(x + w / 2, y + h - 0.012, title, ha='center', va='top', fontsize=tsize, fontweight='bold', color=INK)
    tx = x + 0.012 if align == 'left' else x + w / 2
    for i, ln in enumerate(lines):
        ax.text(tx, y + h - 0.045 - i * 0.03, ln, ha=align, va='top', fontsize=lsize, color=INK)


def arrow(ax, a, b, col=SUB, ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=0.9, color=col, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def design():
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.86); ax.axis('off')
    L = 0.024

    def blk(x, y, w, h, title, lines, col, x2=None, lines2=()):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                                    fc=LIGHT.get(col, '#f5f5f5'), ec=col, lw=1.0))
        ax.text(x + 0.012, y + h - 0.012, title, ha='left', va='top', fontsize=7.4, fontweight='bold', color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + 0.012, y + h - 0.05 - i * L, ln, ha='left', va='top', fontsize=6.3, color=INK)
        for i, ln in enumerate(lines2):
            ax.text(x2, y + h - 0.05 - i * L, ln, ha='left', va='top', fontsize=6.3, color=INK)

    blk(0.00, 0.625, 0.30, 0.235, '1  Data', ['Static images, Poisson code, T = 10:', '   MNIST, CIFAR-10',
        'Event streams, native frames, T = 20:', '   N-MNIST, CIFAR10-DVS', 'N-MNIST controls without temporal',
        'order: shuffled time bins; rate frames'], C_REF)
    blk(0.33, 0.625, 0.67, 0.235, '2  Architectures (Section 3.2)',
        ['FC-400: one fully-connected layer', 'Conv1-64, Conv2-256: global convolution', 'Local-64/128/256: per-location convolution',
         'Local-64-avgupdate, Local-64-wta:', '   intermediate configurations', '2L / 3L stacked local STDP (depth)'], C_REF,
        x2=0.69, lines2=['Factors of the decomposition:', 'F1 spatial average before / after', '     the spiking nonlinearity',
                         'F2 per-location / averaged update', 'F3 learning-side winner-take-all', '6 distinct cells (Section 4.1)'])
    blk(0.00, 0.29, 0.485, 0.305, '3a  STDP: 22 conditions on one baseline',
        ['baseline: multiplicative STDP, lateral inhibition', '   (k-WTA), L1 normalisation, per-sample traces',
         'subtractive arm, 7 removals: noli, nonorm, nowta,', '   batchmean, additive, noltd, naive',
         'additive arm, 10 additions: ip, thresh, l2, sleep,', '   rstdp, rstdp_neg, triplet, hetero, structural,',
         '   bcm; 4 factorial combinations', 'controls: frozen random weights; R-STDP with', '   shuffled, constant or flipped reward'], C_STDP)
    blk(0.515, 0.29, 0.485, 0.305, '3b  Surrogate gradient and controls',
        ['end-to-end SG (ATan surrogate, BPTT, Adam)', 'SG with the STDP k-winner-take-all (k = M/10)',
         'SG with a firing-rate penalty (Appendix A)', 'supervised layer-local rule: own loss per layer,',
         '   no gradient between layers', 'hybrid: frozen Local-64 STDP layer + SG layer',
         'batch size: each rule at its own and at the', "   other rule's (control)"], C_SG)
    blk(0.00, 0.00, 0.485, 0.26, '4  Shared frozen readout (Section 3.6)',
        ['mean spike count of the representation layer', 'standardisation + logistic regression,',
         '   identical for every model', 'primary: final-epoch weights;',
         '   also: checkpoint chosen on 10% of training data', '5 seeds, 50 epochs for every rule',
         'bootstrap 95% intervals, Welch tests with Holm', '   correction within each panel'], C_3)
    blk(0.515, 0.00, 0.485, 0.26, '5  Metrics (Section 3.7)',
        ['test accuracy, also relative to random weights', 'firing rate of every layer',
         'synaptic operations counted per layer (Eq. 13)', 'effective rank; dead and saturated units',
         'update signal-to-noise ratio; reward reliability', 'inter-spike intervals (Section 4.7)',
         'tau x V_th operating regime (Section 4.6)'], C_3)
    arrow(ax, (0.30, 0.76), (0.33, 0.76))
    arrow(ax, (0.50, 0.625), (0.30, 0.595))
    arrow(ax, (0.80, 0.625), (0.80, 0.595))
    arrow(ax, (0.24, 0.29), (0.24, 0.26))
    arrow(ax, (0.70, 0.29), (0.42, 0.26))
    arrow(ax, (0.485, 0.13), (0.515, 0.13))
    os.makedirs(OUT, exist_ok=True)
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'rev1_design.{e}'), bbox_inches='tight')
    plt.close(fig)


def grid(ax, x, y, n, s, col, fill=None, lw=0.6):
    for i in range(n):
        for j in range(n):
            ax.add_patch(plt.Rectangle((x + i * s, y + j * s), s, s, fc=(fill[i][j] if fill else 'white'),
                                       ec=col, lw=lw))


def architectures():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.1), gridspec_kw=dict(width_ratios=[0.62, 1.45, 1.0], wspace=0.08))
    for ax in axs:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    # (a) FC-400
    ax = axs[0]
    ax.text(0.0, 1.0, '(a) FC-400', fontsize=7.5, fontweight='bold', va='top')
    for k in range(7):
        ax.add_patch(plt.Circle((0.18, 0.17 + k * 0.08), 0.035, fc='white', ec=C_REF, lw=0.8))
    for k in range(5):
        ax.add_patch(plt.Circle((0.72, 0.25 + k * 0.08), 0.04, fc=LIGHT[C_STDP], ec=C_STDP, lw=0.9))
        for kk in range(7):
            ax.plot([0.215, 0.68], [0.17 + kk * 0.08, 0.25 + k * 0.08], color='#cfcfcf', lw=0.3, zorder=0)
    ax.text(0.18, 0.04, 'flattened\ninput spikes', ha='center', fontsize=5.8)
    ax.text(0.72, 0.12, '$M=400$\nLIF', ha='center', fontsize=6.0)
    ax.text(0.5, 0.79, 'lateral inhibition:\nonly the top $k=M/10$\nfire at each step', ha='center', fontsize=5.8, color=SUB)

    # (b) forward ordering
    ax = axs[1]
    ax.text(0.0, 1.0, '(b) Forward ordering (F1), Eqs. (1) and (2)', fontsize=7.5, fontweight='bold', va='top')
    s_ = 0.032

    def chip(x, y, t, col):
        ax.text(x, y, t, ha='center', va='center', fontsize=6.0, linespacing=1.1,
                bbox=dict(fc=LIGHT.get(col, 'white') if col != 'w' else 'white', ec=SUB if col == 'w' else col,
                          lw=0.6, boxstyle='round,pad=0.3'))
    for row, (yy, title, steps) in enumerate([
            (0.50, 'global convolution (Conv): drive averaged, then one LIF;\n'
                   'one spike vector per image = dense layer on $\\bar p$',
             [('mean\nover $\\ell$', 'w'), ('LIF', C_STDP), ('$s_t\\in\\{0,1\\}^M$', None)]),
            (0.07, 'per-location convolution (Local): LIF at every location,\n'
                   'spikes averaged afterwards',
             [('LIF at\neach $\\ell$', C_STDP), ('mean\nover $\\ell$', 'w'), ('$\\bar s_t\\in[0,1]^M$', None)])]):
        grid(ax, 0.01, yy, 4, s_, '#888888')
        ax.add_patch(plt.Rectangle((0.01, yy + 2 * s_), 2 * s_, 2 * s_, fc='none', ec=INK, lw=1.0))
        ax.text(0.01, yy - 0.045, 'patches $p_{t,\\ell}$', fontsize=5.8)
        ax.text(0.5, yy + 0.33, title, ha='center', va='top', fontsize=6.0, color=INK, linespacing=1.15)
        ax.text(0.245, yy + 0.115, '$u_{t,\\ell}=W^{\\top}p_{t,\\ell}$', ha='center', fontsize=6.0)
        arrow(ax, (0.15, yy + 0.065), (0.33, yy + 0.065))
        xs = [0.42, 0.62, 0.86]
        for i, ((t, col), x) in enumerate(zip(steps, xs)):
            if col is None:
                ax.text(x, yy + 0.065, t, ha='center', va='center', fontsize=6.2)
            else:
                chip(x, yy + 0.065, t, col)
            if i < 2:
                arrow(ax, (x + 0.07, yy + 0.065), (xs[i + 1] - (0.07 if i == 0 else 0.11), yy + 0.065))
    ax.text(0.5, -0.03, '$5\\times5$ kernel, stride 2, padding 2; the same weights $W$ ($M$ filters) in both',
            ha='center', fontsize=5.7, color=SUB)

    # (c) update and gate
    ax = axs[2]
    ax.text(0.0, 1.0, '(c) Update (F2) and gate (F3)', fontsize=7.5, fontweight='bold', va='top')
    ax.text(0.0, 0.86, 'F2 averaged: $\\Delta W\\propto\\bar p\\otimes\\bar s$', fontsize=6.1)
    ax.text(0.0, 0.78, 'F2 per-location: $\\Delta W\\propto\\frac{1}{L}\\sum_{\\ell}p_{\\ell}\\otimes s_{\\ell}$', fontsize=6.1)
    ax.text(0.0, 0.69, 'F3: potentiate only the $k$ neurons', fontsize=6.1)
    ax.text(0.0, 0.64, '      with the largest post-trace', fontsize=6.1)
    rows = [('Conv1-64', 'glob.', 'avg.', 'on'), ('Local-64-avgupdate', 'loc.', 'avg.', 'off'),
            ('Local-64-wta', 'loc.', 'loc.', 'on'), ('Local-64', 'loc.', 'loc.', 'off')]
    xs = [0.0, 0.62, 0.77, 0.91]
    for x, h in zip(xs, ['configuration', 'F1', 'F2', 'F3']):
        ax.text(x, 0.53, h, fontsize=6.0, fontweight='bold')
    ax.plot([0, 1], [0.505, 0.505], color=SUB, lw=0.5)
    for i, r in enumerate(rows):
        for x, v in zip(xs, r):
            ax.text(x, 0.45 - i * 0.07, v, fontsize=5.9)
    ax.text(0.0, 0.10, 'Global forward + per-location update\nequals the averaged update (no location\n'
            'index): six distinct cells of 2x2x2.', fontsize=5.7, color=SUB)
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'rev1_architectures.{e}'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    design()
    architectures()
    print('wrote', OUT)
