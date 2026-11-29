"""
Revision (reviewer 3.8) - build the second event benchmarks once.
=================================================================
Turns CIFAR10-DVS / DVS128-Gesture into the same kind of object the N-MNIST
pipeline consumes: binary event frames [N, T, 2, H, W] over T = 20 time bins.

Pipeline (identical for both datasets):
  1. SpikingJelly integrates the raw events into T frames per sample,
     split by *time* (as for N-MNIST), at the native 128x128 resolution.
  2. Each frame is sum-pooled 4x4 -> 32x32 (close to N-MNIST's 34x34), which
     keeps the event count and discards only sub-cell position.
  3. Counts are binarised with ONE dataset-level threshold, the smallest
     integer theta for which the fraction of active (pixel, bin) cells on the
     training split is <= --active (default 0.10). A single global threshold
     keeps relative activity between samples, bins and polarities intact.
  4. Split: DVS128-Gesture uses its official train/test split. CIFAR10-DVS has
     none, so we take the usual stratified 9:1 split (900/100 per class) with a
     fixed permutation (seed 0), stored in the cache so every run shares it.

Output: <root>/frames_T<T>_32.npz with x_train, y_train, x_test, y_test (uint8)
and the metadata needed to describe the preprocessing in the paper.

Usage:
    python paper_experiments/rev1/prep_dvs.py --dataset cifar10dvs
    python paper_experiments/rev1/prep_dvs.py --dataset dvsgesture

CIFAR10-DVS downloads itself (figshare) into <root>/download. DVS128-Gesture
cannot be downloaded by script: put DvsGesture.tar.gz, gesture_mapping.csv,
LICENSE.txt and README.txt from
https://ibm.ent.box.com/s/3hiq58ww1pbbjrinh367ykfdf60xsfm8/folder/50167556794
into <root>/download first.
"""

import argparse
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
POOL = 4


def _pool(frames: np.ndarray) -> np.ndarray:
    """[T, 2, 128, 128] counts -> [T, 2, 32, 32] counts (sum-pool 4x4)."""
    T, C, H, W = frames.shape
    return frames.reshape(T, C, H // POOL, POOL, W // POOL, POOL).sum(axis=(3, 5))


def _collect(ds) -> tuple:
    xs, ys = [], []
    for i in range(len(ds)):
        f, y = ds[i]
        xs.append(_pool(np.asarray(f, dtype=np.float32)))
        ys.append(int(y))
        if (i + 1) % 500 == 0:
            print(f'  pooled {i + 1}/{len(ds)}', flush=True)
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['cifar10dvs', 'dvsgesture'])
    ap.add_argument('--T', type=int, default=20)
    ap.add_argument('--active', type=float, default=0.10,
                    help='target fraction of active (pixel, bin) cells after binarisation')
    ap.add_argument('--root', default=None)
    args = ap.parse_args()

    root = args.root or os.path.join(ROOT, 'data', args.dataset)
    os.makedirs(root, exist_ok=True)
    kw = dict(root=root, data_type='frame', frames_number=args.T, split_by='time')

    if args.dataset == 'cifar10dvs':
        from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS
        x, y = _collect(CIFAR10DVS(**kw))
        rng = np.random.RandomState(0)
        tr_idx, te_idx = [], []
        for c in np.unique(y):
            idx = rng.permutation(np.where(y == c)[0])
            n_te = len(idx) // 10
            te_idx.extend(idx[:n_te]); tr_idx.extend(idx[n_te:])
        tr_idx, te_idx = np.sort(tr_idx), np.sort(te_idx)
        x_tr, y_tr, x_te, y_te = x[tr_idx], y[tr_idx], x[te_idx], y[te_idx]
        split = 'stratified 9:1 per class, RandomState(0) permutation'
    else:
        from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
        x_tr, y_tr = _collect(DVS128Gesture(train=True, **kw))
        x_te, y_te = _collect(DVS128Gesture(train=False, **kw))
        split = 'official train/test split'

    # One global threshold, chosen on the training split only.
    theta = 1
    while (x_tr >= theta).mean() > args.active:
        theta += 1
    b_tr = (x_tr >= theta).astype(np.uint8)
    b_te = (x_te >= theta).astype(np.uint8)

    meta = dict(dataset=args.dataset, T=args.T, pool=POOL, theta=int(theta),
                target_active=args.active,
                active_train=float(b_tr.mean()), active_test=float(b_te.mean()),
                active_at_theta1=float((x_tr >= 1).mean()),
                n_train=int(len(y_tr)), n_test=int(len(y_te)),
                n_classes=int(len(np.unique(y_tr))), split=split,
                shape=list(b_tr.shape[1:]))
    out = os.path.join(root, f'frames_T{args.T}_32.npz')
    np.savez_compressed(out, x_train=b_tr, y_train=y_tr, x_test=b_te, y_test=y_te)
    with open(out.replace('.npz', '.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
