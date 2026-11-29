"""
Revision task lists (NEUCOM-D-26-17351).
========================================
Writes one text file per experiment group under slurm/rev1/tasks/, one shell
command (= one run, one seed) per line. paper_experiments/rev1/run_group.sh runs PACK
consecutive lines side by side on ONE GPU - the networks are small, so several
runs share a GPU and the billed GPU-hours drop accordingly. A group is run with

    paper_experiments/rev1/run_group.sh <group> [PACK] [FIRST] [LAST]

Every command carries --skip-existing: a chunk that times out or is
resubmitted only repeats the runs whose shard is still missing.

Budget choices (to keep GPU-hours down): five seeds everywhere; conditions
that are exact no-ops on a panel are not re-run; one further event dataset
(CIFAR10-DVS).

All runs use --protocol rev1 (final-epoch accuracy as the headline metric,
validation-selected and best-on-test logged alongside, per-layer firing rates
for the synaptic-operation count) and write to new rev1_* experiment tags;
the published exp6_/exp7_/exp8_ shards are never touched.

    python paper_experiments/rev1/make_tasks.py            # write + summarise
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'slurm', 'rev1', 'tasks')

S5 = [42, 123, 777, 1000, 2025]
S10 = S5          # five seeds everywhere (budget decision, 2026-11-15)
# Batch size (decided after a batch-size pilot): each
# rule keeps its published batch size - STDP 2048 on MNIST / CIFAR-10 (256 on
# N-MNIST and CIFAR10-DVS, the ModelConfig defaults), SG 256. At 256 several
# STDP mechanisms on MNIST decay sooner and lower (batchmean 63 -> 47, bcm
# 63 -> 55 at epoch 50); at 2048 the rev1 runs reproduce the published
# checkpoints bit for bit. STDP at 256 and SG at 2048 are kept as controls.
U = 'python paper_experiments/exp6_unified/run_unified.py --protocol rev1 --skip-existing'
U256 = U + ' --batch_size 256'
U2048 = U + ' --batch_size 2048'
G = 'python paper_experiments/exp7_sg/run_sg.py --protocol rev1 --skip-existing'
HY = 'python paper_experiments/exp8_hybrid/run_hybrid.py --protocol rev1'

CONDITIONS = [  # the 22 conditions of Table 4
    'baseline', 'noli', 'nonorm', 'nowta', 'batchmean', 'additive', 'noltd', 'naive',
    'ip', 'thresh', 'l2', 'sleep', 'rstdp', 'rstdp_neg', 'triplet', 'hetero',
    'structural', 'bcm', 'hetero+rstdp', 'hetero+structural', 'rstdp+structural',
    'hetero+rstdp+structural']
PANELS = {  # the 15 architecture-dataset panels of Table 12
    'cifar':  ['fc', 'conv', 'conv2', 'conv_local', 'conv_local_128', 'conv_local_256'],
    'mnist':  ['fc', 'conv', 'conv2', 'conv_local', 'conv_local_128'],
    'nmnist': ['fc', 'conv', 'conv2', 'conv_local'],
}
SG_ARCHS = ['fc', 'conv_local_64', 'conv_local_128', 'conv2_local']
DECOMP = [('conv', 'baseline'), ('conv', 'nowta'),
          ('conv_local_avgupd', 'baseline'), ('conv_local_avgupd', 'nowta'),
          ('conv_local_wta', 'baseline'), ('conv_local', 'baseline')]
SG_EP = {'dvsgesture': 200}


def seeds(ss):
    return ' '.join(str(s) for s in ss)


def halves(ss):
    """One command per seed; run_tasks.sh packs several onto a GPU."""
    return [[s] for s in ss]


# Exact no-ops, not re-run. The learning-side WTA is not part of the
# per-location families, so `nowta` changes nothing there; structural regrowth
# never fires on them (no dead units), so `structural` and every combination
# that only adds it reproduce their parent row. The analysis fills these rows
# from the parent condition and marks them as such.
LOCAL_PANELS = ('conv_local', 'conv_local_128', 'conv_local_256')
NOOP_ON_LOCAL = {'nowta': 'baseline', 'structural': 'baseline',
                 'hetero+structural': 'hetero', 'rstdp+structural': 'rstdp',
                 'hetero+rstdp+structural': 'hetero+rstdp'}


# One training length for every rule and every experiment (decision 2026-11-15):
# the submitted version trained STDP for 25 epochs and SG for 100, which
# reviewer 3 lists as a confound. STDP is flat after ~5 epochs; SG reaches
# within 1-2 pp of its 100-epoch accuracy by epoch 50.
EPOCHS = 50
STDP_EP = {'dvsgesture': 200}   # 1.1k training samples: not scheduled, see below


def stdp(exp, ds, arch, cond, ss, extra=''):
    if '--epochs' not in extra and '--random-init' not in extra:
        extra = f'{extra} --epochs {STDP_EP.get(ds, EPOCHS)}'.strip()
    return [f'{U} --experiment {exp} --dataset {ds} --arch {arch} --conditions {cond} '
            f'--seeds {seeds(h)} {extra}'.strip() for h in halves(ss)]


def sg(exp, ds, arch, ss, tag, extra=''):
    ep = f'--epochs {SG_EP.get(ds, EPOCHS)}' if '--epochs' not in extra else ''
    return [f'{G} --experiment {exp} --dataset {ds} --arch {arch} --tag {tag} '
            f'--seeds {seeds(h)} {ep} {extra}'.strip() for h in halves(ss)]


groups = {}

S3 = S5[:3]                                      # three seeds for the controls

# ── E1 + E2: every headline number again, 10 seeds ──────────────────────────
t = []
for ds, archs in PANELS.items():
    for arch in archs:
        for c in CONDITIONS:
            if arch in LOCAL_PANELS and c in NOOP_ON_LOCAL:
                continue
            t += stdp('rev1_stdp', ds, arch, c, S10, '--snr-batches 16')
        t += stdp('rev1_stdp', ds, arch, 'baseline', S10, '--random-init')
groups['e1_ablation'] = t

t = []
for ds in PANELS:                               # E2: all six distinct cells, all datasets
    # Self-contained: the four cells shared with e1_ablation are listed here
    # too (same tag and flags, so --skip-existing runs each of them only once).
    for arch, c in DECOMP:
        t += stdp('rev1_stdp', ds, arch, c, S10, '--snr-batches 16')
    for arch in ('conv', 'conv_local', 'conv_local_avgupd', 'conv_local_wta'):
        t += stdp('rev1_stdp', ds, arch, 'baseline', S10, '--random-init')
groups['e2_decomp'] = t

t = []                                          # Table 8: depth
for arch in ['local2_fc_s_sim', 'local2_fc_s_seq', 'local2_fc_m_sim', 'local2_fc_m_seq',
             'local2_conv_sim', 'local2_conv_seq', 'local3_seq']:
    t += stdp('rev1_stdp', 'cifar', arch, 'baseline', S10)
for arch in ['local2_conv_sim', 'local2_conv_seq']:
    t += stdp('rev1_stdp', 'mnist', arch, 'baseline', S10)
for arch in ['local2_conv_w_sim', 'local2_conv_w_seq']:
    for c in ['baseline', 'hetero']:
        t += stdp('rev1_stdp', 'cifar', arch, c, S10, '--batch_size 512')  # memory, as published
groups['e1_depth'] = t

t = []                                          # Table 9 (+ SG on N-MNIST, new) and Table 11
for ds in ['cifar', 'mnist', 'nmnist']:
    for arch in SG_ARCHS:
        t += sg('rev1_sg', ds, arch, S10, 'plain')
for ds in ['cifar', 'nmnist']:
    for h in halves(S10):
        t.append(f'{HY} --skip-existing --experiment rev1_hybrid --dataset {ds} --arch conv '
                 f'--epochs-sg {EPOCHS} --epochs-stdp {EPOCHS} --seeds {seeds(h)}')
groups['e1_sg_hybrid'] = t

# ── E3: supervision and training budget ─────────────────────────────────────
t = []
for ds in ['cifar', 'mnist']:
    for arch in SG_ARCHS:
        # batch-size control: SG at the STDP batch size (2048), three seeds;
        # the STDP counterpart (256) is rev1_conv_bs256 + rev1_stdp_bs256
        t += sg('rev1_sg', ds, arch, S3, 'bs2048', '--batch-size 2048')
        # supervised, layer-local (no gradient across layers)
        t += sg('rev1_sg', ds, arch, S10, 'local-online', '--local online')
        if arch in ('conv_local_64', 'conv2_local'):
            t += sg('rev1_sg', ds, arch, S10, 'local-bptt', '--local bptt')
# STDP at the SG batch size (256), the other direction of the batch control
# (decision 2026-11-18: the whole revision is computed on one cluster, so this
# control is part of the main plan rather than a pilot). Three
# seeds for every condition on the two Local-64 panels, where the comparison
# with 2048 enters the response letter; one seed for the other families
# (run-time / memory check).
B256 = lambda cmds: [c.replace(U, U256) for c in cmds]
for c in [c for c in CONDITIONS if c not in NOOP_ON_LOCAL]:
    for ds in ['mnist', 'cifar']:
        t += B256(stdp('rev1_stdp_bs256', ds, 'conv_local', c, S3, '--snr-batches 16'))
for ds, arch, cs in [('mnist', 'fc', ['baseline', 'ip', 'rstdp', 'hetero']),
                     ('cifar', 'conv', ['baseline', 'hetero']),
                     ('cifar', 'conv2', ['baseline']),
                     ('cifar', 'conv_local_256', ['baseline', 'rstdp']),
                     ('nmnist', 'conv_local', ['baseline'])]:
    for c in cs:
        t += B256(stdp('rev1_stdp_bs256', ds, arch, c, S3[:1], '--snr-batches 16'))
for arch in ['local2_conv_sim', 'local2_conv_w_sim']:
    t += B256(stdp('rev1_stdp_bs256', 'cifar', arch, 'baseline', S3[:1]))
# Convergence curves need no extra runs: every run logs accuracy every 5 epochs.
groups['e3_supervision_budget'] = t

# ── E4: is the R-STDP effect carried by the reward? ─────────────────────────
t = []
modes = ['--reward-mode shuffle', '--reward-mode ones'] + \
        [f'--reward-mode flip --reward-flip-p {p}' for p in (0.1, 0.25, 0.5)]
E4_PANELS = [('mnist', 'conv_local'), ('cifar', 'conv_local'), ('mnist', 'conv_local_128'),
             ('cifar', 'conv_local_128'), ('cifar', 'conv_local_256'),
             ('mnist', 'fc'), ('nmnist', 'fc'), ('nmnist', 'conv_local')]
for ds, arch in E4_PANELS:                       # references (shared with e1_ablation)
    for c in ['baseline', 'rstdp']:
        t += stdp('rev1_stdp', ds, arch, c, S10, '--snr-batches 16')
    t += stdp('rev1_stdp', ds, arch, 'baseline', S10, '--random-init')
t += stdp('rev1_stdp', 'mnist', 'conv_local', 'rstdp_neg', S10, '--snr-batches 16')
for m in modes:                                  # full dose-response on the +9.8 pp panel
    t += stdp('rev1_stdp', 'mnist', 'conv_local', 'rstdp', S10, f'{m} --snr-batches 16')
for m in modes[:2]:
    t += stdp('rev1_stdp', 'mnist', 'conv_local', 'rstdp_neg', S10, f'{m} --snr-batches 16')
    t += stdp('rev1_stdp', 'cifar', 'conv_local', 'rstdp', S10, f'{m} --snr-batches 16')
for ds, arch in [('mnist', 'conv_local_128'), ('cifar', 'conv_local_128'),
                 ('cifar', 'conv_local_256'), ('mnist', 'fc'), ('nmnist', 'fc'),
                 ('nmnist', 'conv_local')]:
    for m in modes[:2]:
        t += stdp('rev1_stdp', ds, arch, 'rstdp', S10, f'{m} --snr-batches 16')
groups['e4_reward'] = t

# ── E5: event data - temporal controls on N-MNIST, two further DVS sets ─────
def event_block(ds, ss, full=False):
    t = []
    for arch, c in DECOMP:
        t += stdp('rev1_event', ds, arch, c, ss)
    if full:                                    # a new dataset: also the event-specific claims
        for c in ['l2', 'ip']:
            t += stdp('rev1_event', ds, 'conv_local', c, ss)
        for arch in ['conv', 'conv_local', 'conv_local_avgupd']:
            t += stdp('rev1_event', ds, arch, 'baseline', ss, '--random-init')
        t += sg('rev1_event', ds, 'conv2_local', ss, 'plain')
    t += sg('rev1_event', ds, 'conv_local_64', ss, 'plain')
    return t
groups['e5_nmnist_controls'] = event_block('nmnist_shuf', S10) + event_block('nmnist_static', S10)
groups['e5_cifar10dvs'] = event_block('cifar10dvs', S10, full=True)
# DVS128-Gesture is prepared in the code (prep_dvs.py, --dataset dvsgesture) but
# not scheduled: one further event dataset was judged enough for the budget.

# ── E6: is the sparse code the rule's or the competition's? ─────────────────
t = []
for ds in ['cifar', 'mnist']:
    for arch in SG_ARCHS:
        t += sg('rev1_sg', ds, arch, S10, 'kwta', '--kwta')
for ds, arch in [('cifar', 'conv_local_64'), ('cifar', 'conv2_local'), ('cifar', 'fc')]:
    for lam in (0.3, 1, 3, 10):
        t += sg('rev1_sg', ds, arch, S5[:3], f'rr{lam}', f'--rate-reg {lam}')
groups['e6_energy'] = t

os.makedirs(OUT, exist_ok=True)
print(f'{"group":24s} {"tasks":>6s} {"runs":>6s}')
tot_t = tot_r = 0
for name, cmds in groups.items():
    with open(os.path.join(OUT, f'{name}.txt'), 'w') as f:
        f.write('\n'.join(cmds) + '\n')
    runs = sum(len(c.split('--seeds ')[1].split(' --')[0].split()) for c in cmds)
    tot_t += len(cmds); tot_r += runs
    print(f'{name:24s} {len(cmds):6d} {runs:6d}')
uniq = {c for cmds in groups.values() for c in cmds}
print(f'{"total":24s} {tot_t:6d}  ({len(uniq)} distinct runs; shared cells run once)')
