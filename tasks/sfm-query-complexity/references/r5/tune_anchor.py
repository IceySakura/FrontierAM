#!/usr/bin/env python3
"""Public-only direct sweep of the same solver called by strong/run.sh.

The public-case oracle and scoring stay in this evaluator. The solver receives
only n, budget, an eval_bits-equivalent callback, and one global configuration.
Use the operator driver for offline-container replay of the frozen executable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
V5 = TASK / "versions/v5"
SPEC = json.loads((V5 / "task.json").read_text())
sys.path[:0] = [str(HERE / "strong"), str((TASK / SPEC["data"]["generator"]).parent)]
from anchor import DEFAULT, Oracle, solve
from sfm_core import SFMOracle, aggregate, smoothed_log_error


def cases(split):
    rows = []
    for key in ("samples", "public"):
        if split in ("both", key):
            manifest = TASK / SPEC["data"][key]
            rows.extend(json.loads(manifest.read_text())["instances"])
    return rows


def run_case(job):
    inst, grid = job
    oracle = SFMOracle(inst)
    if "instance_sha256" in inst and oracle.instance_sha256 != inst["instance_sha256"]:
        raise RuntimeError(f"public oracle fingerprint mismatch: {inst['id']}")
    n, budget = inst["n"], inst["budget"]
    actual_queries = 0

    def evaluate(data, count):
        nonlocal actual_queries
        if not 0 < count <= budget - actual_queries:
            raise RuntimeError("query budget exceeded")
        actual_queries += count
        packed = np.frombuffer(data, np.uint8).reshape((count, (n + 7) // 8))
        return oracle.eval_batch(np.unpackbits(packed, axis=1, bitorder="little")[:, :n].astype(bool))

    results = {}
    for tag, options in grid.items():
        actual_queries = 0
        client = Oracle(n, budget, evaluate)
        t0 = time.monotonic()
        solve(client, replace(DEFAULT, **options))
        elapsed = time.monotonic() - t0
        assert actual_queries == client.used <= budget
        witness = np.array([bool(b & client.best_mask) for b in client.bits])
        value = float(oracle.eval_mask(witness))
        results[tag] = {
            **{key: inst[key] for key in ("id", "family", "regime", "split", "n", "budget")},
            "ok": True, "queried": actual_queries, "wall_s": elapsed, "f_hat": value,
            "smoothed_log_error": smoothed_log_error(value, inst["f_star"]),
            "subset": np.flatnonzero(witness).tolist(),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("both", "samples", "public"), default="both")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grid", default='{"default": {}}', help="JSON object: label -> global options")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    grid = json.loads(args.grid)
    rows = {tag: [] for tag in grid}
    jobs = [(i, grid) for i in cases(args.split)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_case, jobs):
            for tag in grid:
                rows[tag].append(result[tag])
    combined = []
    for tag, values in rows.items():
        entry = {"tag": tag, "options": grid[tag], **aggregate(values), "rows": values}
        combined.append(entry)
    combined.sort(key=lambda result: result["raw_error"])
    for c in combined:
        values = " ".join(f"{r['mean_smoothed_log_error']:.3f}" for r in c["families"].values())
        print(f"{c['tag']:26s} E={c['raw_error']:.8f} | {values}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(combined, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
