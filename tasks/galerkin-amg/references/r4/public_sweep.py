#!/usr/bin/env python3
"""Replay public-only AMGr tuning with the official operator driver's verifier."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
VERSION = HERE.parents[1] / "versions" / "v3"
sys.path.insert(0, str(VERSION / "generation"))
import amg_core as grading

sys.path.insert(0, str(HERE / "strong"))
import entry


CASES = []


def load_public(split):
    for folder in ("samples", "public"):
        if split != folder and split != "both":
            continue
        data = json.loads((VERSION / "data" / folder / "instances.json").read_text())
        if data["split"] != folder:
            raise ValueError(f"{folder} was expected")
        for case in data["instances"]:
            A = grading.generate_instance(case)
            if grading.csr_sha256(A) != case["matrix_sha256"]:
                raise ValueError(f"{case['id']}: CSR hash mismatch")
            CASES.append((case, A))


def setups(budget):
    base, degree, low, aggressive = entry.PROFILES
    eq = replace(base, balance=0.25, degree=7)
    eq_half = replace(degree, balance=0.50, degree=6, drop=0.15)
    return {
        "frozen": (entry.default_profiles(budget), True),
        "wide": (entry.PROFILES, True),
        "no-refine": (entry.PROFILES, False),
        "compact": ((aggressive, base, degree) if budget == 7.5 else (base, degree), True),
        "extra": ((aggressive, base, degree, low, eq, eq_half) if budget == 7.5
                  else (base, degree, low, eq, eq_half), True),
        "balanced": ((aggressive, base, eq, eq_half) if budget == 7.5 else (base, eq, eq_half), True),
        "balanced-first": ((aggressive, eq, base, eq_half) if budget == 7.5 else (eq, base, eq_half), True),
        "balanced-small": ((aggressive, eq, base) if budget == 7.5 else (eq, base), True),
        "degree-first": ((degree, aggressive, base, low) if budget == 7.5 else (degree, base, low), True),
    }


def measure(job):
    i, name, setup_s = job
    case, matrix = CASES[i]
    cap, budget = case["n_coarse_max"], case["gamma_max"]
    profiles, refine = setups(budget)[name]
    t0 = time.monotonic()
    out = entry.build_hierarchy(matrix, cap, budget, setup_s=setup_s, profiles=profiles, refine=refine)
    elapsed = time.monotonic() - t0
    result = grading.evaluate_hierarchy(matrix, out, cap, budget)
    return {"id": case["id"], "family": case["family"], "regime": case["regime"],
            "solve_s": elapsed, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("samples", "public", "both"), default="samples")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--setup-s", type=float, default=2.60)
    parser.add_argument("--modes", nargs="+", choices=tuple(setups(7.5)),
                        default=["frozen", "compact", "no-refine", "balanced-small", "balanced-first", "extra"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    load_public(args.split)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode in args.modes:
            rows = list(pool.map(measure, ((i, mode, args.setup_s) for i in range(len(CASES)))))
            stats = grading.aggregate(rows)
            stats.update(name=mode, failures=sum(not r["ok"] for r in rows),
                         max_solve_s=max(r["solve_s"] for r in rows), rows=rows)
            results.append(stats)
            print(f"{mode}: E={stats['raw_error']:.6f}, failures={stats['failures']}, "
                  f"max setup {stats['max_solve_s']:.3f}s", flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
