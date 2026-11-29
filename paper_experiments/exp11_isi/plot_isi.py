"""
Exp11 figure — ISI distributions for STDP vs SG on CIFAR-10.
Reads results/exp11_isi_shards/, writes results/figures/exp11_isi/.
Run: python paper_experiments/exp11_isi/plot_isi.py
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
SHARDS = os.path.join(RESULTS, "exp11_isi_shards")
OUT = os.path.join(RESULTS, "figures", "exp11_isi")

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
COLOR = {"stdp": "#1b9e77", "sg": "#3182bd"}
LABEL = {"stdp": "Local STDP", "sg": "Surrogate Gradient"}


def main(dataset="cifar"):
    # Canonical rule comparison: STDP=Local-64 (conv_local), SG=V_th 1.0.
    # (Other shards exist for the arch sweep / matched-rate control.)
    data = {}
    for f in glob.glob(os.path.join(SHARDS, f"isi_*_{dataset}_*.json")):
        d = json.load(open(f))
        if d["rule"] == "stdp" and d.get("arch", "conv_local") != "conv_local":
            continue
        if d["rule"] == "sg" and abs(d.get("lif_vth", 1.0) - 1.0) > 1e-6:
            continue
        data[d["rule"]] = d
    if not data:
        raise SystemExit(f"No exp11 shards in {SHARDS}")

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for rule in ("stdp", "sg"):
        if rule not in data:
            continue
        d = data[rule]
        hist = np.array(d["isi_hist"], dtype=float)
        if hist.sum() == 0:
            continue
        x = np.arange(len(hist))
        p = hist / hist.sum()
        ax.plot(x[1:], p[1:], color=COLOR[rule], lw=2.3, marker="o", ms=4,
                label=f"{LABEL[rule]}  (mean {d['isi_mean']:.1f}, CV {d['isi_cv']:.2f})")
    ax.set_xlabel("Inter-spike interval (timesteps)")
    ax.set_ylabel("Probability")
    ax.set_title("ISI distribution: STDP fires regularly & sparsely (peaked ISI, low CV);\n"
                 "SG fires irregularly & densely (short ISI, high CV)", fontsize=10)
    ax.legend()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"exp11_isi_{dataset}.{ext}"))
    plt.close(fig)
    print(f"wrote exp11_isi/exp11_isi_{dataset}.{{png,pdf}}")
    for rule, d in data.items():
        print(f"  {rule:5} mean_ISI={d['isi_mean']:.2f} median={d['isi_median']:.1f} "
              f"CV={d['isi_cv']:.2f} n={d['n_isi']} fr={d['overall_fr']:.4f}")


if __name__ == "__main__":
    main()
