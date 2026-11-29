"""
Exp9 figure — Activity Collapse: firing rate & dead-neuron fraction over
training epochs, for {global, local} STDP x {baseline, naive} on CIFAR-10.

Reads shards from results/exp9_collapse_shards/, writes PNG+PDF to
results/figures/exp9_collapse/.

Run:
    python paper_experiments/exp9_activity_collapse/plot_collapse.py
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
SHARDS = os.path.join(RESULTS, "exp9_collapse_shards")
OUT = os.path.join(RESULTS, "figures", "exp9_collapse")

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

STYLE = {  # (arch, condition) -> (label, color, linestyle)
    ("conv", "baseline"):       ("global STDP, baseline", "#d95f02", "-"),
    ("conv", "naive"):          ("global STDP, naive",    "#d95f02", "--"),
    ("conv_local", "baseline"): ("Local STDP, baseline",  "#1b9e77", "-"),
    ("conv_local", "naive"):    ("Local STDP, naive",     "#1b9e77", "--"),
}


def load(dataset="cifar"):
    out = {}
    for f in glob.glob(os.path.join(SHARDS, f"collapse_*_{dataset}_*.json")):
        d = json.load(open(f))
        out[(d["arch"], d["condition"])] = d
    return out


def main(dataset="cifar"):
    data = load(dataset)
    if not data:
        raise SystemExit(f"No exp9 shards found in {SHARDS}")

    fig, (axf, axd) = plt.subplots(1, 2, figsize=(12, 4.8))
    for key, (lab, c, ls) in STYLE.items():
        if key not in data:
            continue
        d = data[key]
        fr = np.array(d["fr_trajectory"]) * 100
        dead = np.array(d["dead_trajectory"]) * 100
        ep = np.arange(1, len(fr) + 1)
        acc = d.get("final_acc")
        suffix = f"  (acc {100*acc:.0f}%)" if acc is not None and not np.isnan(acc) else ""
        axf.plot(ep, fr, color=c, ls=ls, lw=2.2, label=lab + suffix)
        axd.plot(ep, dead, color=c, ls=ls, lw=2.2, label=lab)

    axf.set_xlabel("Training epoch"); axf.set_ylabel("Mean firing rate (%)")
    axf.set_title("Activity collapse: firing rate")
    axf.legend(fontsize=8, loc="best")
    axd.set_xlabel("Training epoch"); axd.set_ylabel("Dead-neuron fraction (%)")
    axd.set_title("Activity collapse: dead neurons")
    axd.set_ylim(-2, 102)
    fig.suptitle("Unstabilised STDP collapses via runaway saturation (firing -> ~100%, acc -> chance);\n"
                 "stabilisers + locality hold a sparse ~9% regime",
                 fontsize=11)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"exp9_activity_collapse_{dataset}.{ext}"))
    plt.close(fig)
    print(f"wrote exp9_collapse/exp9_activity_collapse_{dataset}.{{png,pdf}}")

    print(f"\n{'arch/condition':28}{'final_fr%':>10}{'final_dead%':>12}{'final_acc%':>11}")
    for key, (lab, _, _) in STYLE.items():
        if key in data:
            d = data[key]
            a = d.get("final_acc")
            astr = f"{100*a:.1f}" if a is not None and not np.isnan(a) else "—"
            print(f"{lab:28}{100*d['final_fr_mean']:>10.2f}"
                  f"{100*d['final_dead_frac']:>12.1f}{astr:>11}")


if __name__ == "__main__":
    main()
