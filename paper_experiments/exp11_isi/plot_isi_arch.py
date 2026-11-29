"""
Exp11 architecture figure — STDP ISI across architectures.

Question: is STDP's regular, sparse firing a property of LOCALITY or of STDP
generally? Compares ISI distribution + CV for STDP under different
architectures (global conv vs per-location/local conv, etc.).

Reads results/exp11_isi_shards/isi_stdp_*, writes results/figures/exp11_isi/.
Run: python paper_experiments/exp11_isi/plot_isi_arch.py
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
LABEL = {"conv": "global STDP (Conv1-64)", "conv_local": "local STDP (Local-64)"}
COLOR = {"conv": "#d95f02", "conv_local": "#1b9e77"}


def main(dataset="cifar"):
    data = {}
    for f in glob.glob(os.path.join(SHARDS, f"isi_stdp_*_{dataset}_*.json")):
        d = json.load(open(f))
        data[d.get("arch", "conv_local")] = d
    if not data:
        raise SystemExit(f"No STDP-arch shards in {SHARDS}")

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for arch, d in sorted(data.items()):
        hist = np.array(d["isi_hist"], dtype=float)
        if hist.sum() == 0:
            continue
        p = hist / hist.sum()
        x = np.arange(len(hist))
        ax.plot(x[1:], p[1:], "-o", color=COLOR.get(arch, "gray"), lw=2.2, ms=4,
                label=f"{LABEL.get(arch, arch)}  (CV {d['isi_cv']:.2f}, fr {100*d['overall_fr']:.1f}%)")
    ax.set_xlabel("Inter-spike interval (timesteps)")
    ax.set_ylabel("Probability")
    ax.set_title("Is STDP regularity from locality or STDP itself?\n"
                 "ISI distribution across STDP architectures", fontsize=10)
    ax.legend()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"exp11_isi_arch_{dataset}.{ext}"))
    plt.close(fig)
    print(f"wrote exp11_isi/exp11_isi_arch_{dataset}.{{png,pdf}}")
    for arch, d in data.items():
        print(f"  {arch:12} CV={d['isi_cv']:.2f} mean_ISI={d['isi_mean']:.2f} fr={d['overall_fr']:.4f}")


if __name__ == "__main__":
    main()
