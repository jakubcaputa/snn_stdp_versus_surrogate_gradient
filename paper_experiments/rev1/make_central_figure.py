#!/usr/bin/env python3
"""Central figure -- revision 1 (rev1 shards, per-layer SOPs). Based on VERSION 3.

Difference from v1/v2. Those were the same *conceptual poster* in two skins:
one schematic, hand-set numbers, no data. Reviewers at Neurocomputing read
Figure 1 as a results preview, so v3 changes the CONTENT, not the styling:
three of the four panels are plotted from the experiment shards, and the
schematic is demoted to a quarter of the canvas.

  (a) mechanism   -- local pair-based update vs. global surrogate gradient,
                     line art + the two update equations. Purely schematic:
                     the measured firing contrast lives in the ISI figure.
  (b) RQ1/RQ3     -- where the gap is: STDP -> SG accuracy under the shared
                     frozen readout, 4 architectures x 2 datasets (dumbbell).
  (c) RQ4 energy  -- accuracy vs. total SOPs per sample (CIFAR-10, log x),
                     with the joint Pareto frontier.
  (d) RQ4 hybrid  -- division of labour: the hybrid clears the STDP depth
                     ceiling at roughly half of SG's inference energy.

Elsevier artwork compliance (see report/neurocomputing.md):
  * drawn at final print size -- 190 mm, the two-column width; include with
    width=\\linewidth inside figure* and do NOT rescale in LaTeX, otherwise the
    point sizes below stop being true. There is deliberately no 90 mm
    single-column variant: four panels at that width push the labels below
    Elsevier's legibility floor -- use --split instead and place the panels
    separately.
  * all figure text 6.5-8 pt at final size; fonts embedded as Type 42 so the
    text stays editable text, not outlines.
  * vector PDF is the submission master; a 600 dpi PNG is written for the
    Editorial Manager preview.
  * no title on the artwork (Elsevier puts the title in the caption).
  * colour is never the only channel: STDP = green circle, SG = blue square,
    hybrid = orange diamond, plus hatching -- readable in grayscale and for
    colour-vision deficiency.
  * --split writes Figure_1a..1d as separate files. Elsevier's artwork guide
    discourages combining different graphs into one image file; use this if
    the editor objects to the 4-panel composite.

Run:
    python paper_experiments/report/make_central_figure_v3.py
    python paper_experiments/report/make_central_figure_v3.py --split
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(HERE, "..", "report", "rev1", "figures")

MM = 1.0 / 25.4
W_DOUBLE = 190 * MM                         # Elsevier two-column width

# --- colour / mark identity -------------------------------------------------
GREEN, BLUE, ORANGE, RED = "#1b7d5f", "#21618c", "#c4661f", "#a83232"
INK, SUB, GRID = "#141414", "#5c5c5c", "#d0d0d0"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.labelsize": 7.0, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False,
    "axes.linewidth": 0.6, "axes.edgecolor": "#3a3a3a",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # editable text in the PDF
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ===========================================================================
# data loading -- every number below comes from the result shards
# ===========================================================================
def _shards(pattern):
    return [json.load(open(f)) for f in glob.glob(os.path.join(RESULTS, pattern))]


def _mean(recs, key, scale=1.0):
    v = [r[key] for r in recs if r.get(key) is not None]
    return float(np.mean(v)) * scale if v else np.nan


import sys as _sys
_sys.path.insert(0, HERE)
import analyze as _A  # per-layer synaptic-operation count of the revision (Section 3.7)


def _total_sop(recs):
    """Network synaptic operations per sample, counted per layer (rev1 definition)."""
    v = [s["total"] for s in (_A.sops(r) for r in recs) if s]
    return float(np.mean(v)) if v else np.nan


def _acc(recs):
    """Final-epoch accuracy of the shared frozen readout, in %."""
    v = [r.get("test_acc_repr", r.get("acc_final")) for r in recs]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) * 100 if v else np.nan


ST = "rev1_stdp_shards/{c}_{ds}_{a}_s*.json"
SGP = "rev1_sg_shards/sg_{a}@plain_{ds}_s*.json"
ARCHS = [("FC-400", "fc", "fc"), ("Local-64", "conv_local", "conv_local_64"),
         ("Local-128", "conv_local_128", "conv_local_128"), ("2L-Conv", "local2_conv_sim", "conv2_local")]
STDP_ENERGY = [("FC-400", "fc"), ("Conv1-64", "conv"), ("Conv2-256", "conv2"),
               ("Local-64", "conv_local"), ("Local-128", "conv_local_128"), ("Local-256", "conv_local_256")]


def load_all():
    d = {"gap": {}, "energy": {"stdp": [], "sg": []}}
    for ds in ("cifar", "mnist"):
        rows = []
        for label, sa, ga in ARCHS:
            stdp, sg = _shards(ST.format(c="baseline", ds=ds, a=sa)), _shards(SGP.format(a=ga, ds=ds))
            if stdp and sg:
                rows.append((label, _acc(stdp), _acc(sg)))
        d["gap"][ds] = rows
    for label, a in STDP_ENERGY:
        r = _shards(ST.format(c="baseline", ds="cifar", a=a))
        if r:
            d["energy"]["stdp"].append((label, _total_sop(r), _acc(r)))
    for label, _, ga in ARCHS:
        r = _shards(SGP.format(a=ga, ds="cifar"))
        if r:
            d["energy"]["sg"].append((label, _total_sop(r), _acc(r)))
    hyb = _shards("rev1_hybrid_shards/hybrid_local64_conv_cifar_s*.json")
    d["energy"]["hybrid"] = ("Hybrid", _total_sop(hyb), _acc(hyb))
    ladder = []
    for label, c, a in [("2-layer STDP", "baseline", "local2_conv_sim"),
                        ("2-layer STDP, wide", "baseline", "local2_conv_w_sim"),
                        ("1-layer STDP", "baseline", "conv_local")]:
        r = _shards(ST.format(c=c, ds="cifar", a=a))
        if r:
            ladder.append((label, _acc(r), _total_sop(r), "stdp"))
    ladder.append(("Hybrid (STDP + SG)", d["energy"]["hybrid"][2], d["energy"]["hybrid"][1], "hybrid"))
    sg2 = _shards(SGP.format(a="conv2_local", ds="cifar"))
    ladder.append(("2-layer SG", _acc(sg2), _total_sop(sg2), "sg"))
    d["ladder"] = sorted(ladder, key=lambda r: r[1])
    return d


# ===========================================================================
# panels
# ===========================================================================
def panel_a(ax):
    """Mechanism: local pair-based update vs. global surrogate gradient.

    Deliberately schematic: the firing signature (ISI CV, spike rate) used to
    sit underneath, but a raster nobody can read at 6.5 pt bought less than the
    space it cost, and the measured version of that contrast is
    Fig.~\\ref{fig:isi} / \\S temporal coding. The networks get the space."""
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    # the cell is wider than it is tall, so a "circle" in data units prints as a
    # flat ellipse; stretch the node height by the cell aspect to get round
    # neurons at any --width-mm
    pos = ax.get_position()
    fig = ax.get_figure()
    aspect = ((pos.width * fig.get_figwidth()) /
              (pos.height * fig.get_figheight()))
    R = 2.5                                    # node radius, x data units

    def net(cx, rule, colour):
        inp = [(cx - 19, y) for y in (46, 60, 74)]
        hid = [(cx, y) for y in (39, 53, 67, 81)]
        out = [(cx + 19, y) for y in (53, 67)]
        for a in inp:
            for b in hid:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=GRID, lw=0.35, zorder=1)
        for a in hid:
            for b in out:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=GRID, lw=0.35, zorder=1)

        if rule == "stdp":
            pre, post = inp[1], hid[1]
            ax.plot([pre[0], post[0]], [pre[1], post[1]], color=colour, lw=2.2, zorder=4)
            for (x, y) in (pre, post):          # the two spike trains the rule sees
                ax.vlines([x - 1.5, x, x + 1.5], y + 3.0, y + 6.2,
                          color=colour, lw=0.8, zorder=5)
        else:
            lx, ly = cx + 27, 60
            ax.scatter([lx], [ly], marker="s", s=18, color=RED, zorder=6)
            ax.text(lx + 1.2, ly + 4.0, "$\\mathcal{L}$", fontsize=7, color=RED,
                    ha="center", va="bottom")
            for (ox, oy) in out:
                ax.plot([ox, lx], [oy, ly], color=RED, lw=0.4, alpha=0.6, zorder=2)
            for a, b in [((lx - 2.4, ly - 1.4), (hid[2][0] + 3.0, hid[2][1] + 1.4)),
                         ((hid[1][0] - 3.0, hid[1][1]), (inp[1][0] + 2.6, inp[1][1]))]:
                ax.add_patch(FancyArrowPatch(a, b, connectionstyle="arc3,rad=-0.28",
                             arrowstyle="-|>", mutation_scale=7, lw=1.1,
                             color=RED, linestyle=(0, (3.2, 1.8)), zorder=5))
        for layer in (inp, hid, out):
            for (x, y) in layer:
                ax.add_patch(Ellipse((x, y), 2 * R, 2 * R * aspect, fc="white",
                                     ec="#4a4a4a", lw=0.6, zorder=3))

    for cx, colour, name, tag in [
            (25, GREEN, "STDP", "LOCAL"),
            (69, BLUE, "Surrogate gradient", "GLOBAL")]:
        ax.text(cx, 99, name, ha="center", va="top", fontsize=8.0,
                fontweight="bold", color=colour)
        ax.text(cx, 91, tag, ha="center", va="top", fontsize=6.8, color=colour,
                fontweight="bold")
    net(25, "stdp", GREEN)
    net(69, "sg", BLUE)

    # the two update rules, stated as equations (Elsevier: editable text)
    ax.text(25, 24, r"$\Delta w_{ij}=f\left(t_j^{\,post}-t_i^{\,pre}\right)$",
            ha="center", va="center", fontsize=7.6, color=INK)
    ax.text(69, 24, r"$\Delta w_{ij}=-\eta\,\partial\mathcal{L}/\partial w_{ij}$",
            ha="center", va="center", fontsize=7.6, color=INK)
    # what the rule actually reads, in words; the surrogate itself (ATan) and
    # the measured firing statistics are left to the caption and to
    # \S temporal coding, so the schematic stays a schematic
    ax.text(25, 10, "each synapse is updated\nfrom the spiking of the two\nneurons it connects",
            ha="center", va="center", fontsize=6.4, color=SUB, linespacing=1.6)
    ax.text(69, 10, "one error signal drives a\ngradient update of every\nweight in the network",
            ha="center", va="center", fontsize=6.4, color=SUB, linespacing=1.6)


def panel_b(ax, gap):
    """Dumbbell: STDP -> SG accuracy under the shared frozen readout."""
    rows, ylabels, y = [], [], 0.0
    order = [("cifar", "CIFAR-10"), ("mnist", "MNIST")]
    group_spans = []
    for ds, dl in order:
        start = y
        for label, a_stdp, a_sg in gap[ds]:
            rows.append((y, label, a_stdp, a_sg))
            ylabels.append(label)
            y += 1.0
        group_spans.append((dl, start, y - 1.0))
        y += 0.9

    for yy, label, a_s, a_g in rows:
        ax.plot([a_s, a_g], [yy, yy], color="#9a9a9a", lw=1.0, zorder=1,
                solid_capstyle="round")
        ax.scatter([a_s], [yy], s=22, marker="o", color=GREEN, zorder=3,
                   edgecolor="white", linewidth=0.4)
        ax.scatter([a_g], [yy], s=22, marker="s", color=BLUE, zorder=3,
                   edgecolor="white", linewidth=0.4)
        ax.text(max(a_s, a_g) + 2.2, yy, f"+{a_g - a_s:.1f}", va="center",
                fontsize=6.2, color=INK)

    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels(ylabels)
    ax.invert_yaxis()
    ax.set_xlim(22, 116)
    ax.set_xticks([30, 50, 70, 90])
    ax.set_xlabel("Test accuracy, shared frozen readout (%)")
    for dl, y0, y1 in group_spans:
        ax.text(24, (y0 + y1) / 2, dl, rotation=90, va="center", ha="center",
                fontsize=6.5, color=SUB, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.4, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", ls="none", color=GREEN, markersize=4, label="STDP"),
        Line2D([0], [0], marker="s", ls="none", color=BLUE, markersize=4,
               label="surrogate gradient")],
        loc="center right", bbox_to_anchor=(1.0, 0.52),
        handletextpad=0.4, borderpad=0.2)


def panel_c(ax, energy):
    """Accuracy vs. energy proxy, CIFAR-10, with the joint Pareto frontier."""
    pts = []
    for label, sop, acc in energy["stdp"]:
        ax.scatter(sop, acc, s=24, marker="o", color=GREEN, zorder=3,
                   edgecolor="white", linewidth=0.4)
        pts.append((sop, acc))
    for label, sop, acc in energy["sg"]:
        ax.scatter(sop, acc, s=24, marker="s", color=BLUE, zorder=3,
                   edgecolor="white", linewidth=0.4)
        pts.append((sop, acc))
    hl, hs, ha_ = energy["hybrid"]
    ax.scatter(hs, ha_, s=34, marker="D", color=ORANGE, zorder=4,
               edgecolor="white", linewidth=0.5)
    pts.append((hs, ha_))

    front, best = [], -1
    for x, yv in sorted(pts):
        if yv > best:
            front.append((x, yv)); best = yv
    fx, fy = zip(*front)
    ax.plot(fx, fy, color="#8a8a8a", ls=(0, (3, 2)), lw=0.8, zorder=2)

    # offsets are hand-tuned: three points sit within a factor of 1.1 in energy
    # (Local-256, hybrid, LocalConv-64 SG), so their labels go to three sides
    stdp_lab = {"Local-64": (5, -8, "left"), "Local-128": (-4, 4, "right"),
                "Local-256": (4, -9, "left"), "Conv1-64": (5, 1, "left"),
                "Conv2-256": (5, 1, "left"), "FC-400": (4, -9, "left")}
    sg_lab = {"Local-64": (5, 3, "left"), "2L-Conv": (-4, 5, "right"),
              "FC-400": (6, -2, "left")}
    for label, sop, acc in energy["stdp"]:
        if label in stdp_lab:
            dx, dy, ha = stdp_lab[label]
            ax.annotate(label, (sop, acc), textcoords="offset points",
                        xytext=(dx, dy), fontsize=5.9, color="#14563f", ha=ha)
    for label, sop, acc in energy["sg"]:
        if label in sg_lab:
            dx, dy, ha = sg_lab[label]
            ax.annotate(label + " (SG)", (sop, acc), textcoords="offset points",
                        xytext=(dx, dy), fontsize=5.9, color="#16456b", ha=ha)
    ax.annotate("hybrid", (hs, ha_), textcoords="offset points",
                xytext=(-5, 2), fontsize=5.9, color=ORANGE, fontweight="bold",
                ha="right")

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Network synaptic operations per sample (log)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(17, 60)
    ax.grid(color=GRID, lw=0.4, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.03, 0.96, "CIFAR-10", transform=ax.transAxes, fontsize=6.5,
            va="top", color=SUB, fontweight="bold")
    ax.text(0.55, 0.985, "at matched width: similar network cost,\n3-4$\\times$ sparser STDP output",
            transform=ax.transAxes, fontsize=6.0, ha="center", va="top",
            color=SUB)


def panel_d(ax, ladder):
    """Division of labour: the hybrid clears the STDP depth ceiling."""
    style = {"stdp": GREEN, "hybrid": ORANGE, "sg": BLUE}
    ys = np.arange(len(ladder))
    for y, (label, acc, sop, kind) in zip(ys, ladder):
        ax.barh(y, acc, height=0.62, color=style[kind], edgecolor="white",
                linewidth=0.6, zorder=3)
        ax.text(acc + 0.8, y, f"{acc:.1f}", va="center", fontsize=6.3, color=INK)
        if not np.isnan(sop):
            ax.text(1.2, y, f"{sop/1e6:.0f}M SOPs", va="center", fontsize=5.9,
                    color="white", zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in ladder])
    ax.set_xlim(0, 62)
    ax.set_xlabel("Test accuracy, shared frozen readout (%)")
    ax.grid(axis="x", color=GRID, lw=0.4, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # the depth ceiling the hybrid repairs
    stdp_best = max(r[1] for r in ladder if r[3] == "stdp")
    ax.axvline(stdp_best, color="#8a8a8a", ls=(0, (3, 2)), lw=0.7, zorder=2)
    ax.text(stdp_best + 0.8, len(ladder) - 0.35, "depth ceiling\nof pure STDP",
            fontsize=5.9, color=SUB, va="center", ha="left")
    ax.set_ylim(-0.7, len(ladder) - 0.1)
    ax.text(0.97, 0.04, "CIFAR-10", transform=ax.transAxes, fontsize=6.5,
            ha="right", va="bottom", color=SUB, fontweight="bold")


# ===========================================================================
def build(width_mm=190.0):
    d = load_all()
    w = width_mm * MM
    fig = plt.figure(figsize=(w, w * 0.66))
    gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.30,
                  left=0.085, right=0.985, top=0.955, bottom=0.085,
                  height_ratios=[1.0, 0.95])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    panel_a(axes[0])
    panel_b(axes[1], d["gap"])
    panel_c(axes[2], d["energy"])
    panel_d(axes[3], d["ladder"])

    for ax, letter in zip(axes, "abcd"):
        ax.text(-0.06 if ax is not axes[0] else 0.0, 1.06, f"({letter})",
                transform=ax.transAxes, fontsize=8, fontweight="bold",
                va="bottom", ha="left", color=INK)
    return fig, axes, d


def save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, stem + ".pdf"))
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=600)
    print(f"wrote {stem}.{{pdf,png}} -> {OUT}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width-mm", type=float, default=190.0,
                   help="canvas width in mm; must equal the width the figure "
                        "will occupy on the page, otherwise LaTeX rescales it "
                        "and the point sizes stop being true (190 = Elsevier "
                        "two-column, ~160 = a single-column text block)")
    p.add_argument("--split", action="store_true",
                   help="also export each panel as its own file (Figure_1a..1d)")
    a = p.parse_args()

    fig, axes, d = build(a.width_mm)
    stem = "rev1_central" if a.width_mm == 190.0 else f"rev1_central_{a.width_mm:.0f}mm"
    save(fig, stem)

    if a.split:
        for ax, letter in zip(axes, "abcd"):
            ext = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
                fig.dpi_scale_trans.inverted()).expanded(1.06, 1.10)
            for e in ("pdf", "png"):
                fig.savefig(os.path.join(OUT, f"Figure_1{letter}.{e}"),
                            bbox_inches=ext, dpi=600)
        print(f"wrote Figure_1a..1d.{{pdf,png}} -> {OUT}")
    plt.close(fig)


if __name__ == "__main__":
    main()
