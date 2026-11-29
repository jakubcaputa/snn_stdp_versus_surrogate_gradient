"""
Exp10 combined figure — accuracy vs inference spike-count across the
(tau, V_th) operating regime, STDP vs SG.

Each point = one (tau, V_th) grid cell. Shows the accuracy-vs-cost trade-off
*cloud* for each learning rule: where each sits in (spikes/sample, accuracy)
space as the LIF hyperparameters vary. STDP clusters at low spike-count;
SG higher. The upper-left is best (high accuracy, few spikes).

Reads results/exp10_regime_shards/, writes results/figures/exp10_regime/.
Run: python paper_experiments/exp10_operating_regime/plot_regime_combined.py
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

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
STYLE = {"stdp": ("STDP", "#1b9e77", "o"), "sg": ("SG", "#3182bd", "s")}


def main(dataset="cifar", arch="conv_local"):
    by = {"stdp": [], "sg": []}
    for f in glob.glob(os.path.join(SHARDS, f"regime_*_{dataset}_*.json")):
        d = json.load(open(f))
        if d.get("arch", "conv_local") != arch:
            continue
        if "spike_count" in d:
            by[d["rule"]].append(d)
    if not any(by.values()):
        raise SystemExit(f"No exp10 shards with spike_count in {SHARDS} "
                         "(rerun run_regime.py to record it)")

    from collections import defaultdict
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for rule, recs in by.items():
        if not recs:
            continue
        lab, c, m = STYLE[rule]
        # average each (tau, V_th) cell over seeds
        cell = defaultdict(lambda: {"acc": [], "spk": []})
        for d in recs:
            k = (d["tau"], d["v_threshold"])
            cell[k]["acc"].append(100 * d["accuracy"]); cell[k]["spk"].append(d["spike_count"])
        keys = list(cell)
        x = [float(np.mean(cell[k]["spk"])) for k in keys]
        y = [float(np.mean(cell[k]["acc"])) for k in keys]
        nseed = max(len(cell[k]["acc"]) for k in keys)
        ax.scatter(x, y, c=c, marker=m, s=70, alpha=0.8, edgecolor="k", linewidth=0.4,
                   label=f"{lab} (cell = mean of {nseed} seeds)")
        bi = int(np.argmax(y))
        ax.scatter([x[bi]], [y[bi]], facecolors="none", edgecolors=c, s=240,
                   linewidth=2, zorder=5)
        ax.annotate(f"{lab} best {y[bi]:.0f}%\n(τ={keys[bi][0]:g}, V={keys[bi][1]:g})",
                    (x[bi], y[bi]), textcoords="offset points", xytext=(8, -4),
                    fontsize=8, color=c)
    ax.set_xlabel("Inference spike-count per sample  (output spikes, T window)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"Accuracy vs inference spike-count across the (τ, V_th) regime — "
                 f"{dataset.upper()} / {arch}\n"
                 "upper-left = high accuracy at low spike cost", fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"exp10_acc_vs_spikes_{arch}_{dataset}.{ext}"))
    plt.close(fig)
    print(f"wrote exp10_regime/exp10_acc_vs_spikes_{arch}_{dataset}.{{png,pdf}}")
    for rule, recs in by.items():
        if recs:
            accs = [100 * d["accuracy"] for d in recs]
            spks = [d["spike_count"] for d in recs]
            print(f"  {rule:5} n={len(recs)} acc[{min(accs):.0f}-{max(accs):.0f}]% "
                  f"spikes[{min(spks):.1f}-{max(spks):.1f}]")


if __name__ == "__main__":
    main()
