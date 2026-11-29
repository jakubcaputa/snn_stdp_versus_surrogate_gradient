"""
Exp11 matched-rate control figure — ISI irregularity (CV) vs firing rate.

Shows whether SG's high ISI-CV survives when its firing rate is throttled
(via LIF threshold) down toward STDP's. If SG stays high-CV at STDP's rate,
the regular/irregular difference is intrinsic to the learning rule, not a
firing-rate artifact.

Reads results/exp11_isi_shards/, writes results/figures/exp11_isi/.
Run: python paper_experiments/exp11_isi/plot_isi_control.py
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


def main(dataset="cifar"):
    sg, stdp = [], []
    for f in glob.glob(os.path.join(SHARDS, f"isi_*_{dataset}_*.json")):
        d = json.load(open(f))
        (sg if d["rule"] == "sg" else stdp).append(d)
    if not sg and not stdp:
        raise SystemExit(f"No exp11 shards in {SHARDS}")
    sg.sort(key=lambda d: d["overall_fr"])

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    if sg:
        fr = [100 * d["overall_fr"] for d in sg]
        cv = [d["isi_cv"] for d in sg]
        ax.plot(fr, cv, "-o", color="#3182bd", lw=2, ms=8, label="SG (V_th sweep)")
        for d in sg:
            ax.annotate(f"V_th={d.get('lif_vth', 1.0):g}",
                        (100 * d["overall_fr"], d["isi_cv"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=8,
                        color="#08519c")
    for d in stdp:
        ax.scatter(100 * d["overall_fr"], d["isi_cv"], color="#1b9e77", s=140,
                   marker="*", zorder=5, edgecolor="k",
                   label=f"STDP (V_th={d.get('lif_vth', '-')})")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.text(ax.get_xlim()[1], 1.02, "Poisson (CV=1)", ha="right", fontsize=8, color="gray")
    ax.set_xlabel("Mean firing rate (%)")
    ax.set_ylabel("ISI irregularity  CV = std/mean")
    ax.set_title("Matched-rate control: SG stays irregular (high CV) even when\n"
                 "throttled toward STDP's firing rate — regularity is intrinsic to the rule",
                 fontsize=10)
    ax.legend(loc="best", fontsize=9)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"exp11_isi_matched_rate_{dataset}.{ext}"))
    plt.close(fig)
    print(f"wrote exp11_isi/exp11_isi_matched_rate_{dataset}.{{png,pdf}}")
    print(f"\n{'rule/Vth':16}{'fr%':>8}{'CV':>8}{'mean_ISI':>10}")
    for d in stdp + sg:
        tag = f"{d['rule']}/{d.get('lif_vth','-')}"
        print(f"{tag:16}{100*d['overall_fr']:>8.2f}{d['isi_cv']:>8.2f}{d['isi_mean']:>10.2f}")


if __name__ == "__main__":
    main()
