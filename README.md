# Local plasticity versus surrogate gradients in spiking neural networks

Code to reproduce every experiment, table and figure of

> *Local Plasticity versus Surrogate Gradients in Spiking Neural Networks: Mechanisms, Limits, and Energy Trade-offs.* Neurocomputing (under revision, manuscript NEUCOM-D-26-17351).

The study compares spike-timing-dependent plasticity (STDP) with surrogate-gradient (SG) training under one protocol:
- 22 plasticity conditions;
- six architecture families;
- four datasets: MNIST, CIFAR-10, N-MNIST and CIFAR10-DVS.

Every network is evaluated with the same frozen logistic-regression readout, and every result is compared with the same network with frozen random weights.

---

## Contents

```
requirements.txt                    exact package versions (Python 3.9, torch 2.2.1)
src/                                datasets, LIF models, STDP updaters
paper_experiments/
  exp6_unified/run_unified.py       STDP: all conditions, architectures and datasets
  exp7_sg/run_sg.py                 surrogate gradient (incl. k-WTA, rate penalty, supervised layer-local)
  exp8_hybrid/run_hybrid.py         frozen STDP first layer + SG second layer
  exp10_operating_regime/           tau x V_th operating-regime grid
  exp11_isi/                        inter-spike-interval analysis
  exp9_activity_collapse/           firing rate during training (supplement)
  exp2_dead_neurons/, exp3_bio_mechanisms/, shared/   modules imported by the runners
  rev1/
    prepare_data.sh                 downloads / builds every dataset
    verify_env.sh                   checks a new machine (~30 min on one GPU)
    make_tasks.py                   writes the task list of every experiment group
    make_tasks_legacy.py            task lists for the regime grid, ISI and collapse runs
    run_group.sh                    runs a task list, several runs per GPU, restartable
    analyze.py                      statistics report (markdown)
    paper_assets.py                 every LaTeX table and data figure of the paper
    make_central_figure.py          Figure 1 (overview)
    make_schematics.py              Figures 2 and 3 (design and architecture schematics)
    check_degenerate_cell.py        numerical check of the degenerate decomposition cell
    patch_stats.py                  input statistics quoted in Section 3.2
    cache_nmnist.py, prep_dvs.py    data preparation helpers
  slurm/rev1/
    array_template.sh               SLURM array template
    tasks/*.txt                     generated task lists (one command per line)
```

## 1. Environment

```bash
python3.9 -m venv venv && . venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

The `spikingjelly` version used (0.0.0.0.15) is not on PyPI, so `requirements.txt` installs it from a pinned GitHub commit. All commands below are run from the repository root inside this environment.

## 2. Data

```bash
paper_experiments/rev1/prepare_data.sh
```

| Dataset | Source | Result |
|---|---|---|
| MNIST, CIFAR-10 | torchvision, downloaded automatically | `out_mnist/`, `out_cifar/` |
| CIFAR10-DVS | spikingjelly (figshare, about 7 GB of archives), downloaded automatically | 20 frames of 32×32, binarised; `data/cifar10dvs/frames_T20_32.npz` (23 MB) |
| N-MNIST | **manual download:** put `Train.zip` and `Test.zip` from https://www.garrickorchard.com/datasets/n-mnist in `data/nmnist/download/` | 20 frames per sample; `data/nmnist_cache/` (3.1 GB) |

The script ends by printing reference values (sample counts, activity, binarisation threshold) so that the data can be checked.

To keep data elsewhere, set `SNN_DATA_ROOT=/path`. The script then uses `/path/mnist`, `/path/cifar`, `/path/nmnist_cache` and `/path/cifar10dvs` instead of the defaults above.

## 3. Check the machine

```bash
paper_experiments/rev1/verify_env.sh          # on a GPU node, about 30 minutes
```

The script:
- reproduces one published result (MNIST, Local-64, `additive`, seed 42, original protocol). The expected values are 0.7127 at the final epoch and 0.7122 at epoch 5. On the reference machine (A100, torch 2.2.1+cu118) they are reproduced bit for bit; a different GPU or CUDA build may differ by up to about 0.5 pp;
- runs every code path once at toy scale;
- must end with `all paths passed`.

## 4. Run the experiments

```bash
python paper_experiments/rev1/make_tasks.py                 # writes paper_experiments/slurm/rev1/tasks/*.txt
paper_experiments/rev1/run_group.sh <group> [PACK=4] [FIRST] [LAST]
```

Each line of a task list is one training run (one seed). `run_group.sh` runs `PACK` lines side by side on the visible GPU. Every command carries `--skip-existing`, so an interrupted group can simply be started again. `FIRST`/`LAST` select a slice of the list, so that one group can be split over several GPUs. On SLURM, adapt the header of `paper_experiments/slurm/rev1/array_template.sh` and submit, for example:

```bash
sbatch --array=0-9 paper_experiments/slurm/rev1/array_template.sh e1_ablation
```

| Group | Runs | GPU-hours (A100, PACK = 4) | Content | Paper |
|---|---|---|---|---|
| `e2_decomp` | 150 | ~25 | six cells of the forward × update × learning-side-WTA decomposition, three datasets, plus frozen random weights | Table 6, Figure 2 |
| `e4_reward` | 230 | ~40 | R-STDP with intact, shuffled, constant and flipped reward; reward reliability; update signal-to-noise ratio | Section 4.3 |
| `e1_sg_hybrid` | 70 | ~10 | SG on four architectures × three datasets; hybrid | Tables 9, 11 |
| `e3_supervision_budget` | 198 | ~25 | supervised layer-local rule; batch-size controls in both directions | Tables 8, 9; supplement |
| `e6_energy` | 76 | ~10 | SG with $k$-winner-take-all; SG with a firing-rate penalty | Section 4.7 |
| `e1_ablation` | 1575 | ~230 | 22 conditions × 15 architecture–dataset panels, plus frozen random weights | Tables 7, 12, Figures 3, 4 |
| `e1_depth` | 65 | ~20 | two- and three-layer STDP | Table 8 |
| `e5_nmnist_controls` | 70 | ~8 | N-MNIST with shuffled time bins and with rate-coded frames | Section 4.1 |
| `e5_cifar10dvs` | 65 | ~5 | decomposition, `l2`, `ip`, frozen random weights and SG on CIFAR10-DVS | Section 4.1 |

The groups share some runs. Together they contain 2,299 distinct runs, about 375 GPU-hours. A finished run is never repeated, even when it appears in several groups.

**Protocol.** Unless noted otherwise, every run uses:
- five seeds (42, 123, 777, 1000, 2025);
- 50 training epochs for every rule;
- batch size 2048 for STDP on static images and 256 for STDP on event data and for SG (both batch sizes are also run as controls);
- final-epoch accuracy of the frozen logistic-regression readout as the primary metric. A checkpoint selected on a held-out 10% of the training set is logged alongside, as is the best test checkpoint, which reproduces the submitted version.

### Analyses kept in the original protocol

The operating-regime grid (Section 4.6), the ISI analysis (Section 4.7) and the activity-collapse figure (supplement) use the original protocol:

```bash
python paper_experiments/rev1/make_tasks_legacy.py
paper_experiments/rev1/run_group.sh l1_regime      # 900 runs: 2 rules x 2 architectures x 3 datasets x 5 tau x 5 V_th x 3 seeds
paper_experiments/rev1/run_group.sh l2_isi         # 18 runs
paper_experiments/rev1/run_group.sh l3_collapse    # 8 runs
python paper_experiments/exp10_operating_regime/plot_regime.py
python paper_experiments/exp10_operating_regime/plot_regime_combined.py
python paper_experiments/exp11_isi/plot_isi.py
python paper_experiments/exp11_isi/plot_isi_control.py
python paper_experiments/exp11_isi/plot_isi_arch.py
python paper_experiments/exp9_activity_collapse/plot_collapse.py
```

## 5. Tables, figures and statistics

```bash
python paper_experiments/rev1/paper_assets.py --metric final     # main text
python paper_experiments/rev1/paper_assets.py --metric val       # supplement (validation-selected checkpoints)
python paper_experiments/rev1/make_central_figure.py             # Figure 1
python paper_experiments/rev1/make_schematics.py                 # Figures 2 and 3
python paper_experiments/rev1/analyze.py --metric final          # full report with every comparison
python paper_experiments/rev1/check_degenerate_cell.py           # Section 3.2: global forward + per-location update = averaged update
python paper_experiments/rev1/patch_stats.py                     # Section 3.2: effective rank 4.4 / 24.8 etc. (CPU, seconds)
```

`paper_assets.py` writes the following into `paper_experiments/report/rev1/`:
- `tables_<metric>.tex`: every table, with labels matching the manuscript;
- `figures/*.pdf`: the figures;
- `numbers_<metric>.json`: every number quoted in the text.

`analyze.py` writes `paper_experiments/results/rev1_report_<metric>.md`. It contains every comparison, with bootstrap 95% confidence intervals and Welch tests, Holm-corrected within each panel.

## Results format

Each run writes one JSON file to `paper_experiments/results/<experiment>_shards/`, for example `rev1_stdp_shards/baseline_cifar_conv_local_s42.json`. The file holds:
- the accuracy under the three checkpoint rules;
- accuracy every five epochs;
- firing rates of every layer (used for synaptic-operation counts);
- reward reliability and update signal-to-noise ratio, where applicable;
- representation metrics.

## Citation

**[to be added on acceptance]**

## License

MIT, see `LICENSE`.
