"""
Task lists for the three analyses that keep the original protocol.
==================================================================
The operating-regime grid (Section 4.6), the inter-spike-interval analysis
(Section 4.7) and the activity-collapse figure (supplement) were not
recomputed for the revision; they use the original protocol (three seeds where
the manuscript says so, best checkpoint as in the submitted version). This
script writes their commands in the same format as make_tasks.py, so that
run_group.sh runs them:

    python paper_experiments/rev1/make_tasks_legacy.py
    paper_experiments/rev1/run_group.sh l1_regime 4

Groups
    l1_regime    tau x V_th grid: 2 rules x 2 architectures x 3 datasets x
                 5 tau x 5 V_th x 3 seeds (900 runs)
    l2_isi       spike-train recording at T = 50: STDP Local-64 and SG Local-64
                 (V_th = 1), SG at V_th = 2, 3, 4 (matched-rate control), three
                 seeds; STDP global convolution and MNIST, one seed (20 runs)
    l3_collapse  firing rate over training, {global, per-location} x
                 {baseline, naive} x {CIFAR-10, MNIST}, one seed (8 runs)

Figures: exp10_operating_regime/plot_regime*.py, exp11_isi/plot_isi*.py,
exp9_activity_collapse/plot_collapse.py (each reads its shards from
paper_experiments/results/).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'slurm', 'rev1', 'tasks')
S3 = [42, 123, 777]

groups = {}

R = 'python paper_experiments/exp10_operating_regime/run_regime.py'
groups['l1_regime'] = [
    f'{R} --rule {rule} --arch {arch} --dataset {ds} --tau {tau} --v_threshold {vth} --seed {s}'
    for rule in ('stdp', 'sg') for arch in ('conv_local', 'fc') for ds in ('cifar', 'mnist', 'nmnist')
    for tau in (2, 3, 5, 8, 12) for vth in (0.3, 0.5, 0.8, 1.2, 2.0) for s in S3]

I = 'python paper_experiments/exp11_isi/run_isi.py'
t = []
for s in S3:
    t.append(f'{I} --rule stdp --arch conv_local --dataset cifar --seed {s}')
    for vth in (1.0, 2.0, 3.0, 4.0):
        t.append(f'{I} --rule sg --lif_vth {vth} --dataset cifar --seed {s}')
t.append(f'{I} --rule stdp --arch conv --dataset cifar --seed 42')
t.append(f'{I} --rule stdp --arch conv_local --dataset mnist --seed 42')
t.append(f'{I} --rule sg --lif_vth 1.0 --dataset mnist --seed 42')
groups['l2_isi'] = t

C = 'python paper_experiments/exp9_activity_collapse/run_collapse.py'
groups['l3_collapse'] = [f'{C} --arch {arch} --condition {c} --dataset {ds} --seed 42'
                         for ds in ('cifar', 'mnist') for arch in ('conv', 'conv_local') for c in ('baseline', 'naive')]

os.makedirs(OUT, exist_ok=True)
for name, cmds in groups.items():
    with open(os.path.join(OUT, f'{name}.txt'), 'w') as f:
        f.write('\n'.join(cmds) + '\n')
    print(f'{name:14s} {len(cmds):5d} runs')
