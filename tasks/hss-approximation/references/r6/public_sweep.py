#!/usr/bin/env python3
"""Tune r6 on the samples/public splits, never private. Uses the v6 driver's scoring."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
os.environ["FRONTIERAM_HSS_VERSION"] = "v6"
from arena.operator_drivers import hss_approximation as driver
from strong import solve

import numpy as np


CASES = []


def load(split):
    task = HERE.parents[1]
    spec = json.loads((task / "versions/v6/task.json").read_text())
    paths = [(name, 12 if name == "samples" else 48) for name in ("samples", "public")
             if split in (name, "all")]
    for name, count in paths:
        rows = json.loads((task / spec["data"][name]).read_text())["instances"]
        if len(rows) != count or any(sp["split"] != name for sp in rows):
            raise RuntimeError(f"unexpected cases in the {name} split")
        for sp in rows:
            a = driver.make_matrix(sp)
            digest = hashlib.sha256(np.ascontiguousarray(a, dtype="<f8")).hexdigest()
            if digest != sp["matrix_sha256"]:
                raise RuntimeError(f"oracle digest mismatch on {sp['id']}; use the pinned evaluator runtime")
            CASES.append((sp, a))


def evaluate(job):
    cfg, seed = job
    rows = []
    for sp, a in CASES:
        n, L, k, budget = (sp[key] for key in ("N", "L", "k", "budget"))
        counts = {"matvec": 0, "rmatvec": 0}

        def query(op, x):
            if x.ndim != 2 or x.shape[0] != n or x.shape[1] <= 0 or not np.isfinite(x).all():
                raise ValueError("invalid test matrix")
            counts[op] += x.shape[1]
            if sum(counts.values()) > budget:
                raise ValueError("query budget exceeded")
            return (a if op == "matvec" else a.T) @ x

        start = time.perf_counter()
        try:
            raw = solve.recover(n, L, k, budget, query, cfg, seed)
            wall = time.perf_counter() - start
            packed = {"D0": solve.encode(raw[0])}
            for name, array in zip(("U", "V", "D"), raw[1:]):
                packed[name] = [solve.encode(array[j]) for j in range(1, L+1)]
            normalized = driver._parse_factors(packed, L, k)
            squared = float(np.sum((a - driver.expand_hss(normalized))**2))
            error = driver.log10_excess(squared, sp["lb_frob2"], cap=driver.ERROR_CAP)
            reason = None
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            error, reason = driver.ERROR_CAP, str(exc)
            wall = time.perf_counter() - start
        rows.append({**{key: sp[key] for key in ("id", "split", "family", "regime", "budget")},
                     **counts, "log10_excess": error, "failure": reason, "wall_s": wall})
    return {"config": asdict(cfg), "seed_offset": seed, **driver.aggregate(rows),
            "failures": sum(r["failure"] is not None for r in rows),
            "max_wall_s": max(r["wall_s"] for r in rows),
            **{s: driver.aggregate([r for r in rows if r["regime"] == s])["raw_error"]
               for s in ("tight", "moderate")},
            **{s: driver.aggregate([r for r in rows if r["split"] == s])["raw_error"]
               for s in {r["split"] for r in rows}},
            "rows": rows}


def grid(phase, group, rank):
    base = solve.Config()
    if phase == "initial":
        return [replace(base, group=g, rank=r) for g, r in itertools.product(
            (0, 1, 2, 4, -1), (1.0, 1.5, 2.0, 3.0, 4.0))]
    base = replace(base, group=group, rank=rank)
    if phase == "fit":
        return [replace(base, fit=f, refit=r, damp=d, refit_damp=rd, jacobi=j, reuse_scout=sc)
                for f, r, d, rd, j, sc in (
                    (0, 0, 0, 0, True, False),
                    (0, 12, 0, 0, True, False),
                    (6, 0, 0, 0, True, False),
                    (12, 0, 0, 0, True, False),
                    (30, 0, 0, 0, True, False),
                    (30, 12, 0, 0, True, False),
                    (30, 3, 0, 0, True, False),
                    (30, 0, .03, 0, True, False),
                    (30, 0, .10, 0, True, False),
                    (30, 12, .03, .10, True, False),
                    (30, 12, .10, .30, True, False),
                    (40, 0, 0, 0, False, False),
                    (30, 0, 0, 0, True, True),
                    (30, 12, 0, 0, True, True),
                )]
    if phase == "cap":
        base = replace(base, fit=24, refit=6)
        return [replace(base, cap=cap, alternations=alt, reuse_scout=sc)
                for cap, alt, sc in itertools.product((0, 1, 2, 3), (0, 1), (False, True))]
    selected = replace(base, fit=12, refit=0, reuse_scout=True, alternations=1)
    if phase == "joint":
        return [replace(selected, group=g, rank=r) for g, r in itertools.product(
            (2, 4, -1), (1.25, 1.5, 1.75, 2.0, 2.5))]
    if phase == "color":
        return [replace(selected, color=c, alternations=a)
                for c, a in itertools.product((0.0, .35, .7, 1.4, 2.8), (1, 2))]
    if phase == "polish":
        return [replace(selected, fit=f, damp=d, alternations=a, cap=c, symmetric=sy, reweight=rw)
                for f, d, a, c, sy, rw in (
                    (6, 0, 1, 0, True, True),
                    (12, 0, 1, 0, True, True),
                    (24, 0, 1, 0, True, True),
                    (12, .03, 1, 0, True, True),
                    (12, .10, 1, 0, True, True),
                    (12, 0, 0, 0, True, True),
                    (12, 0, 2, 0, True, True),
                    (12, 0, 4, 0, True, True),
                    (12, 0, 1, 1, True, True),
                    (12, 0, 1, 2, True, True),
                    (12, 0, 1, 0, False, True),
                    (12, 0, 1, 0, True, False),
                )]
    if phase == "confirm":
        return [
            replace(selected, fit=f, damp=d, alternations=a, color=c)
            for f, d, a, c in (
                (0, 0, 2, 0),
                (6, 0, 2, 0),
                (12, 0, 0, 0),
                (12, 0, 1, 0),
                (12, 0, 2, 0),
                (12, 0, 4, 0),
                (12, 0, 8, 0),
                (12, 0, 2, .35),
                (12, .03, 2, 0),
                (24, 0, 2, 0),
            )
        ]
    if phase == "symmetric":
        return [replace(selected, alternations=2, sym_sweeps=s) for s in (0, 1, 2, 4)]
    if phase == "finish":
        return [
            replace(selected, wide_rank=w, alternations=a, sym_sweeps=s, color=c)
            for w, a, s, c in (
                (0, 2, 1, 0), (0, 4, 1, 0), (0, 4, 2, 0),
                (2, 4, 1, 0), (2.5, 4, 1, 0), (3, 4, 1, 0),
                (2, 4, 2, 0), (2.5, 4, 2, 0),
                (2.5, 4, 2, .35), (2.5, 8, 2, 0),
            )
        ]
    if phase == "rank-near":
        selected = replace(selected, alternations=4, sym_sweeps=2, wide_rank=2.5)
        return [
            replace(selected, rank=r, wide_rank=w)
            for r, w in ((1.375, 2.5), (1.625, 2.5), (1.5, 3.5), (1.5, 4), (1.5, 5))
        ]
    return [solve.FROZEN]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", "samples", "public"), default="all")
    parser.add_argument("--phase", choices=("initial", "fit", "cap", "joint", "color", "polish",
                                            "confirm", "symmetric", "finish", "rank-near", "frozen"),
                        default="initial")
    parser.add_argument("--group", type=int, default=-1)
    parser.add_argument("--rank", type=float, default=1.5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    load(args.split)
    print(f"Verified matrix digests for {len(CASES)} {args.split} cases", flush=True)
    jobs = list(itertools.product(grid(args.phase, args.group, args.rank), args.seeds))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        results = []
        for row in pool.map(evaluate, jobs):
            results.append(row)
            print(f"E={row['raw_error']:.7f} tight={row['tight']:.6f} moderate={row['moderate']:.6f} "
                  f"max={row['max_wall_s']:.3f}s fail={row['failures']} "
                  f"seed={row['seed_offset']} {row['config']}", flush=True)
    args.out.write_text(json.dumps({"split": args.split, "phase": args.phase, "results": results},
                                   indent=1, allow_nan=False) + "\n")
    best = min(results, key=lambda row: row["raw_error"])
    print(f"Best: E={best['raw_error']:.9f} {best['config']}", flush=True)


if __name__ == "__main__":
    main()
