#!/bin/bash
## Prepare every dataset the revision runs need (run once, from the repo root,
## inside the python environment; needs internet for MNIST, CIFAR-10 and
## CIFAR10-DVS). Everything lands under the repo unless SNN_DATA_ROOT is set.
##
##   paper_experiments/rev1/prepare_data.sh
##
##  MNIST, CIFAR-10   torchvision download into out_mnist/ and out_cifar/ ($DATA/mnist,
##                    $DATA/cifar when SNN_DATA_ROOT is set)
##  N-MNIST           NOT downloadable by script. Put Train.zip and Test.zip
##                    (https://www.garrickorchard.com/datasets/n-mnist) into
##                    $DATA/nmnist/download/ first, or copy a ready
##                    $DATA/nmnist_cache/ (4 .npy files, 3.1 GB) - then this
##                    step is skipped.
##  CIFAR10-DVS       downloaded by spikingjelly (figshare, ~7 GB of zips),
##                    turned into $DATA/cifar10dvs/frames_T20_32.npz (23 MB).
set -e
cd "$(dirname "$0")/../.."
DATA=${SNN_DATA_ROOT:-$PWD/data}; mkdir -p "$DATA"
echo "== MNIST / CIFAR-10"
# same layout as _resolve_data_dir: <SNN_DATA_ROOT>/{mnist,cifar} if set, else out_mnist/, out_cifar/
if [ -n "$SNN_DATA_ROOT" ]; then MN="$DATA/mnist"; CI="$DATA/cifar"; else MN=out_mnist; CI=out_cifar; fi
python -I - "$MN" "$CI" <<'P'
import sys, torchvision
mn, ci = sys.argv[1], sys.argv[2]
torchvision.datasets.MNIST(mn, train=True, download=True); torchvision.datasets.MNIST(mn, train=False, download=True)
torchvision.datasets.CIFAR10(ci, train=True, download=True); torchvision.datasets.CIFAR10(ci, train=False, download=True)
print('ok')
P
echo "== N-MNIST"
if ls "$DATA"/nmnist_cache/x_train_T20.npy >/dev/null 2>&1; then
    echo "cache present, skipped"
else
    Z="$DATA/nmnist/download"
    [ -f "$Z/Train.zip" ] && [ -f "$Z/Test.zip" ] || { echo "missing $Z/Train.zip / Test.zip (see header)"; exit 1; }
    ( cd "$Z" && md5sum -c <<'M'
20959b8e626244a1b502305a9e6e2031  Train.zip
69ca8762b2fe404d9b9bad1103e97832  Test.zip
M
    )
    # spikingjelly extracts the zips and integrates 20 frames per sample (split by
    # time) on first use; the cache script then stores the binary frames.
    python paper_experiments/rev1/cache_nmnist.py
fi
echo "== CIFAR10-DVS"
if [ -f "$DATA/cifar10dvs/frames_T20_32.npz" ]; then echo "frames present, skipped"
else python paper_experiments/rev1/prep_dvs.py --dataset cifar10dvs --root "$DATA/cifar10dvs"; fi
echo "== expected values (reference build)"
python - "$DATA" <<'P'
import json, sys, os, numpy as np
d = sys.argv[1]
m = json.load(open(os.path.join(d, 'cifar10dvs', 'frames_T20_32.json')))
ok = m['theta'] == 17 and m['n_train'] == 9000 and m['n_test'] == 1000
print(f"CIFAR10-DVS theta={m['theta']} (17) n_train={m['n_train']} (9000) n_test={m['n_test']} (1000) active={m['active_train']:.4f} (0.0966)", 'OK' if ok else 'MISMATCH')
x = np.load(os.path.join(d, 'nmnist_cache', 'x_test_T20.npy'), mmap_mode='r')
n = np.load(os.path.join(d, 'nmnist_cache', 'y_train_T20.npy')).shape[0]
a = float(np.asarray(x[:2000]).mean())
print(f"N-MNIST n_train={n} (59997) test shape={x.shape} (10000, 20, 2, 34, 34) active[:2000]={a:.4f} (0.0464)",
      'OK' if n == 59997 and x.shape == (10000, 20, 2, 34, 34) else 'MISMATCH')
P
echo "data ready in $DATA"
