"""
Dataset utilities for MNIST and CIFAR-10.
Self-contained - no external dependencies on other repos.
"""

import torchvision
from torch.utils.data import Subset
import torch


class _TemporalControl(torch.utils.data.Dataset):
    """Temporal-structure controls for N-MNIST (revision, reviewer 3.8).

    Both keep every sample's per-pixel event statistics and remove the order
    of events in time, so any accuracy that survives does not depend on it.

    nmnist_shuf   - the T time bins of each sample are randomly permuted
                    (fresh permutation on every access). Each bin's spatial
                    pattern and the exact spike count are preserved.
    nmnist_static - the sample is collapsed to its per-pixel firing rate over
                    the T bins and re-sampled i.i.d. per bin (Bernoulli), i.e.
                    it is turned into a rate-coded frame like MNIST/CIFAR.
                    Expected spike count per pixel is preserved.

    Output frames are {0,1} floats, so the runners' `> 0` binarisation is a
    no-op on them.
    """

    def __init__(self, base, mode: str):
        self.base, self.mode = base, mode

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]                      # x: [T, C, H, W], z-scored
        b = (x > 0).float()
        if self.mode == 'nmnist_shuf':
            return b[torch.randperm(b.shape[0])], y
        p = b.mean(dim=0, keepdim=True).expand_as(b)
        return (torch.rand_like(b) < p).float(), y


def get_datasets(dataset: str, data_dir: str, train_subset_size: int = None,
                 test_subset_size: int = None, T: int = 20):
    """
    Returns train and test datasets for MNIST, CIFAR-10, or N-MNIST.

    Args:
        dataset: 'mnist' / 'cifar' / 'nmnist'
        data_dir: dataset root. For mnist/cifar this is where torchvision
            downloads; for nmnist it must contain `frames_number_<T>_split_by_time/`
            built by spikingjelly (e.g. the directory under
            $SCRATCH/snn_operating_point/out_nmnist).
        train_subset_size / test_subset_size: optional subsampling.
        T: frames-per-sample for nmnist. Must match the pre-built frames dir.

    Returns:
        train_dataset, test_dataset
    """
    ds = dataset.lower()

    if ds == 'mnist':
        train_dataset = torchvision.datasets.MNIST(
            root=data_dir,
            train=True,
            transform=torchvision.transforms.ToTensor(),
            download=True
        )
        test_dataset = torchvision.datasets.MNIST(
            root=data_dir,
            train=False,
            transform=torchvision.transforms.ToTensor(),
            download=True
        )
    elif ds in ('cifar', 'cifar10'):
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=True,
            transform=torchvision.transforms.ToTensor(),
            download=True
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=False,
            transform=torchvision.transforms.ToTensor(),
            download=True
        )
    elif ds in ('cifar10dvs', 'dvsgesture'):
        # Second event benchmarks (revision). Frames are pre-built once by
        # paper_experiments/rev1/prep_dvs.py into <data_dir>/frames_T<T>_32.npz:
        # binary uint8 [N, T, 2, 32, 32] plus labels and a fixed train/test split.
        import os
        import numpy as np
        from torch.utils.data import TensorDataset
        cache = os.path.join(data_dir, f'frames_T{T}_32.npz')
        if not os.path.exists(cache):
            raise FileNotFoundError(
                f'{cache} not found - run paper_experiments/rev1/prep_dvs.py '
                f'--dataset {ds} first.')
        z = np.load(cache)

        def _mk(split):
            x = torch.from_numpy(z[f'x_{split}']).float()
            y = torch.from_numpy(z[f'y_{split}']).long()
            return TensorDataset(x, y)
        train_dataset, test_dataset = _mk('train'), _mk('test')
    elif ds in ('nmnist', 'n_mnist', 'n-mnist', 'nmnist_shuf', 'nmnist_static'):
        # Native event dataset. spikingjelly's NMNIST expects `root` to contain
        # an already-built `frames_number_<T>_split_by_time/{train,test}/` tree.
        # Location: see nmnist_root() in exp2_dead_neurons/run_stdp_3factor.py.
        # Fast path: paper_experiments/rev1/cache_nmnist.py stores the whole
        # dataset once as binary uint8 frames ("at least one event"), which is
        # exactly what every runner reduces the z-scored frames to (`> 0`), so
        # results are unchanged while the per-sample .npz reads disappear.
        import os
        import numpy as np
        _root = os.environ.get('SNN_DATA_ROOT', os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
        _cdir = os.path.join(_root, 'nmnist_cache')
        _files = [os.path.join(_cdir, f'{k}_{sp}_T{T}.npy')
                  for sp in ('train', 'test') for k in ('x', 'y')]
        if all(os.path.exists(f) for f in _files) and not os.environ.get('NMNIST_NO_CACHE'):
            from torch.utils.data import TensorDataset

            def _mk(fx, fy):
                x = torch.from_numpy(np.load(fx))            # uint8 [N, T, 2, 34, 34]
                return TensorDataset(x, torch.from_numpy(np.load(fy)).long())
            train_dataset, test_dataset = _mk(*_files[:2]), _mk(*_files[2:])
            if ds in ('nmnist_shuf', 'nmnist_static'):
                train_dataset = _TemporalControl(train_dataset, ds)
                test_dataset = _TemporalControl(test_dataset, ds)
            return train_dataset, test_dataset

        from spikingjelly.datasets.n_mnist import NMNIST
        from torchvision.transforms import Compose, Normalize

        class _EventToTensor(torch.nn.Module):
            def forward(self, x):
                return torch.from_numpy(x).float()

        # Per-channel z-score (stats taken from the operating-point project).
        transform_pipeline = Compose([
            _EventToTensor(),
            Normalize((0.180647, 0.180247), (0.753486, 0.696370)),
        ])

        train_dataset = NMNIST(
            root=data_dir, train=True, data_type='frame',
            frames_number=T, split_by='time', transform=transform_pipeline,
        )
        test_dataset = NMNIST(
            root=data_dir, train=False, data_type='frame',
            frames_number=T, split_by='time', transform=transform_pipeline,
        )
        if ds in ('nmnist_shuf', 'nmnist_static'):
            train_dataset = _TemporalControl(train_dataset, ds)
            test_dataset = _TemporalControl(test_dataset, ds)
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Supported: mnist, cifar/cifar10, nmnist")

    # Subsample for quick experiments if subset sizes are specified
    if train_subset_size is not None:
        train_indices = torch.randperm(len(train_dataset))[:train_subset_size]
        train_dataset = Subset(train_dataset, train_indices)
    if test_subset_size is not None:
        test_indices = torch.randperm(len(test_dataset))[:test_subset_size]
        test_dataset = Subset(test_dataset, test_indices)
    
    return train_dataset, test_dataset
