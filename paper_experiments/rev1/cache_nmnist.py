"""
Revision speed-up: cache N-MNIST once as binary uint8 frames.
=============================================================
The N-MNIST panels were ~6x slower than the MNIST ones only because every
sample is a separate .npz read from disk on every access. All runners reduce a
frame to "pixel had at least one event" (`> 0` after z-scoring, i.e. raw count
>= 1), so storing exactly that bit loses nothing. src/datasets.py picks the
cache up automatically when it exists (NMNIST_NO_CACHE=1 disables it).

    python paper_experiments/rev1/cache_nmnist.py
"""
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)
os.environ['NMNIST_NO_CACHE'] = '1'
from datasets import get_datasets  # noqa: E402
from paper_experiments.exp2_dead_neurons.run_stdp_3factor import data_root, nmnist_root  # noqa: E402

T = 20
src = nmnist_root()     # spikingjelly builds frames from <src>/download/{Train,Test}.zip if needed
out = os.path.join(data_root(), 'nmnist_cache')
os.makedirs(out, exist_ok=True)
for split, ds in zip(('train', 'test'), get_datasets('nmnist', src, T=T)):
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=512, shuffle=False, num_workers=14):
        xs.append((x > 0).to(torch.uint8).numpy()); ys.append(np.asarray(y))
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.save(os.path.join(out, f'x_{split}_T{T}.npy'), x)
    np.save(os.path.join(out, f'y_{split}_T{T}.npy'), y)
    print(split, x.shape, x.dtype, 'active fraction', float(x.mean()), flush=True)
