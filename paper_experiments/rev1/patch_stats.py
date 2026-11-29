"""
Input statistics quoted in Section 3.2 (reviewer comment 5.6).
==============================================================
For the global convolution the drive is W^T p_bar, where p_bar is the spatial
average of the 5x5x3 input patches (stride 2, padding 2, as in the models).
This script reports, on CIFAR-10 test images, the effective rank (Eq. 11,
Roy & Vetterli), the variance share of the top three principal components and
the mean pairwise Pearson correlation of the 75 coordinates, for
  - the averaged patch p_bar (one vector per image), and
  - the individual per-location patches (what the per-location family sees),
under the rate code (pixel intensity = expected spike probability per step)
and, as a check, under one Poisson sample.

    python paper_experiments/rev1/patch_stats.py [--n 1000] [--cifar-dir DIR]
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shared'))
from metrics import effective_rank  # noqa: E402


def patches(x):
    """[N, C, 32, 32] -> [N, L=256, 75] patches, 5x5 kernel, stride 2, padding 2."""
    xp = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)))
    out = [xp[:, :, i:i + 5, j:j + 5].reshape(len(x), -1) for i in range(0, 32, 2) for j in range(0, 32, 2)]
    return np.stack(out, 1)


def stats(Z):
    Zc = Z - Z.mean(0)
    ev = np.linalg.eigvalsh(Zc.T @ Zc)[::-1]
    C = np.corrcoef(Z.T)
    iu = np.triu_indices_from(C, 1)
    return effective_rank(Z), 100 * ev[:3].sum() / ev.sum(), C[iu].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1000, help='number of test images')
    ap.add_argument('--cifar-dir', default=None,
                    help='directory holding cifar-10-batches-py (default: $SNN_DATA_ROOT/cifar, else out_cifar/)')
    a = ap.parse_args()
    root = os.environ.get('SNN_DATA_ROOT')
    cdir = a.cifar_dir or (os.path.join(root, 'cifar') if root else os.path.join(HERE, '..', '..', 'out_cifar'))
    d = pickle.load(open(os.path.join(cdir, 'cifar-10-batches-py', 'test_batch'), 'rb'), encoding='latin1')
    X = d['data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.
    rng = np.random.RandomState(0)
    x = X[rng.choice(len(X), a.n, replace=False)]
    print(f'CIFAR-10 test set, {a.n} images; 5x5x3 patches (dimension 75), stride 2, padding 2')
    print(f'{"input":28s} {"effective rank":>15s} {"top-3 variance":>15s} {"mean corr.":>11s}')
    for enc in ('rate', 'poisson'):
        xi = x if enc == 'rate' else (rng.rand(*x.shape) < x).astype(np.float32)
        P = patches(xi)
        for name, Z in (('averaged patch', P.mean(1)),
                        ('per-location patches', P.reshape(-1, 75)[rng.choice(P.shape[0] * P.shape[1], 100000, replace=False)])):
            er, v3, c = stats(Z)
            print(f'{name + " (" + enc + ")":28s} {er:15.1f} {v3:14.1f}% {c:11.2f}')


if __name__ == '__main__':
    main()
