"""
Race-safe sharded results IO for Experiment 6.
==============================================
``shared/io_utils.append_result`` does a read-modify-write on one JSON file —
fine for sequential runs, but a SLURM array of parallel tasks all appending to
``exp6_unified.json`` will corrupt it. The full sweep is exactly such an array.

Fix: each run writes its OWN file under ``results/<experiment>_shards/<run_id>.json``
(one writer per file → no contention). The analyzer reads all shards (plus any
legacy monolithic ``<experiment>.json``) via ``load_sharded``. ``merge_shards``
optionally consolidates them into the monolithic file for archival.

This module deliberately has no torch/heavy deps so the analyzer can import it
without pulling in the model code.
"""

import glob
import json
import os
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"


def shards_dir(experiment: str) -> Path:
    p = RESULTS_DIR / f"{experiment}_shards"
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_shard(experiment: str, run_id: str, entry: dict) -> Path:
    """Write one result record to its own file. Atomic via temp+rename so a
    half-written shard is never read by a concurrent analyzer."""
    entry = dict(entry)
    entry.setdefault('timestamp', datetime.now().isoformat())
    entry.setdefault('run_id', run_id)
    path = shards_dir(experiment) / f"{run_id}.json"
    tmp = path.with_suffix('.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(entry, f, indent=2)
    os.replace(tmp, path)
    return path


def load_sharded(experiment: str) -> list:
    """Merge legacy monolithic <experiment>.json (if any) with all shards.
    Shards win on run_id collisions (they are the newer per-task writes)."""
    records, seen = [], set()
    shard_files = sorted(glob.glob(str(shards_dir(experiment) / "*.json")))
    for fp in shard_files:
        try:
            with open(fp) as f:
                r = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue  # skip a shard mid-write / corrupt; don't fail the analysis
        records.append(r)
        seen.add(r.get('run_id'))
    legacy = RESULTS_DIR / f"{experiment}.json"
    if legacy.exists():
        with open(legacy) as f:
            for r in json.load(f):
                if r.get('run_id') not in seen:
                    records.append(r)
    return records


def merge_shards(experiment: str) -> Path:
    """Consolidate shards (+legacy) into the monolithic <experiment>.json."""
    records = load_sharded(experiment)
    out = RESULTS_DIR / f"{experiment}.json"
    with open(out, 'w') as f:
        json.dump(records, f, indent=2)
    return out
