"""
Exp10 figure — Operating-regime heatmaps: accuracy over (tau, V_th) for STDP
vs SG on CIFAR-10, plus a "stable operating area" summary.

Reads results/exp10_regime_shards/, writes results/figures/exp10_regime/.
Run: python paper_experiments/exp10_operating_regime/plot_regime.py
"""
import json
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, "..", "results"))
SHARDS = os.path.join(RESULTS, "exp10_regime_shards")
OUT = os.path.join(RESULTS, "figures", "exp10_regime")

plt.rcParams.update({"font.size": 11, "figure.dpi": 150, "savefig.bbox": "tight"})

WITHIN = 5.0   # "stable area" = cells within WITHIN pp of that rule's own best


def load(dataset="cifar", arch="conv_local"):
    by = {}
    for f in glob.glob(os.path.join(SHARDS, f"regime_*_{dataset}_*.json")):
        d = json.load(open(f))
        if d.get("arch", "conv_local") != arch:
            continue
        by.setdefault(d["rule"], []).append(d)
    return by


def grid(records):
    """Mean accuracy per (tau, V_th) cell, averaged over seeds."""
    from collections import defaultdict
    taus = sorted({r["tau"] for r in records})
    vths = sorted({r["v_threshold"] for r in records})
    cell = defaultdict(list)
    for r in records:
        cell[(r["v_threshold"], r["tau"])].append(100 * r["accuracy"])
    A = np.full((len(vths), len(taus)), np.nan)
    for (v, t), vals in cell.items():
        A[vths.index(v), taus.index(t)] = float(np.mean(vals))
    return taus, vths, A


def main(dataset="cifar", arch="conv_local"):
    by = load(dataset, arch)
    rules = [r for r in ("stdp", "sg") if r in by]
    if not rules:
        raise SystemExit(f"No exp10 {arch} shards for {dataset} in {SHARDS}")

    fig, axes = plt.subplots(1, len(rules), figsize=(6.2 * len(rules), 5.0), squeeze=False)
    summary = {}
    # shared colour scale across panels for honest comparison
    vmax = max(100 * r["accuracy"] for recs in by.values() for r in recs)
    for ax, rule in zip(axes[0], rules):
        taus, vths, A = grid(by[rule])
        im = ax.imshow(A, origin="lower", aspect="auto", cmap="viridis",
                       vmin=10, vmax=vmax)
        ax.set_xticks(range(len(taus))); ax.set_xticklabels([f"{t:g}" for t in taus])
        ax.set_yticks(range(len(vths))); ax.set_yticklabels([f"{v:g}" for v in vths])
        ax.set_xlabel(r"membrane $\tau$"); ax.set_ylabel(r"threshold $V_{th}$")
        best = np.nanmax(A)
        stable = np.nansum(A >= best - WITHIN)
        total = np.sum(~np.isnan(A))
        summary[rule] = (best, stable, total)
        ax.set_title(f"{rule.upper()}  (best {best:.1f}%,  "
                     f"stable {stable}/{total} cells)")
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if not np.isnan(A[i, j]):
                    ax.text(j, i, f"{A[i,j]:.0f}", ha="center", va="center",
                            fontsize=7, color="w")
        fig.colorbar(im, ax=ax, fraction=0.046, label="accuracy (%)")
    fig.suptitle(f"Operating regime — {arch} on {dataset.upper()}: accuracy over membrane "
                 r"$\tau$ $\times$ threshold $V_{th}$"
                 "\n(per-panel: cells within 5pp of own best; SG = reduced epochs)",
                 fontsize=10)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"exp10_operating_regime_{arch}_{dataset}.{ext}"))
    plt.close(fig)
    print(f"wrote exp10_regime/exp10_operating_regime_{arch}_{dataset}.{{png,pdf}}")
    for rule, (best, stable, total) in summary.items():
        print(f"  {rule:5} best={best:.1f}%  stable_area={stable}/{total} "
              f"({100*stable/total:.0f}% of grid)")


if __name__ == "__main__":
    main()
