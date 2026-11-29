"""Shared I/O utilities for paper experiments.

All experiments store results in paper_experiments/results/ as JSON + numpy.
This module provides helpers so every experiment writes in the same format,
making the final analysis scripts simple.
"""

import json
import os
import numpy as np
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"


def results_path(experiment_name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{experiment_name}.json"


def figures_path() -> Path:
    p = RESULTS_DIR / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return p


def reps_path(experiment_name: str) -> Path:
    p = RESULTS_DIR / "reps" / experiment_name
    p.mkdir(parents=True, exist_ok=True)
    return p


def append_result(experiment_name: str, entry: dict) -> None:
    """Append a single result entry to the experiment JSON file.
    Thread-unsafe but fine for sequential HPC runs.
    """
    entry['timestamp'] = datetime.now().isoformat()
    path = results_path(experiment_name)
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    else:
        data = []
    data.append(entry)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_results(experiment_name: str) -> list:
    path = results_path(experiment_name)
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def save_reps(experiment_name: str, run_id: str,
              X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray, y_test: np.ndarray,
              W: np.ndarray = None) -> Path:
    """Save spike count representations for later geometry analysis."""
    p = reps_path(experiment_name)
    fname = p / f"{run_id}.npz"
    kwargs = dict(X_train=X_train, y_train=y_train,
                  X_test=X_test, y_test=y_test)
    if W is not None:
        kwargs['W'] = W
    np.savez_compressed(fname, **kwargs)
    return fname


def load_reps(experiment_name: str, run_id: str) -> dict:
    fname = reps_path(experiment_name) / f"{run_id}.npz"
    data = np.load(fname)
    return dict(data)
