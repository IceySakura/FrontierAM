#!/usr/bin/env python3
"""Pre-registered public-only sweep (12 samples + 48 public = 60 instances) for sfm-query-complexity v4 (r4).

Runs all 36 pre-registered configurations (18 CJK14 + 18 ALS20) plus the weak anchor on public data only.
Never touches data/private/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
V4_DIR = ROOT / 'tasks/sfm-query-complexity/versions/v4'
sys.path.insert(0, str(V4_DIR / 'generation'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from candidates import CANDIDATE_MAP, CANDIDATES, OracleSession  # noqa: E402
from sfm_core import ERROR_CAP, FAMILIES, SFMOracle, aggregate, smoothed_log_error  # noqa: E402


def _eval_one_config(args_tuple: tuple[str, list[dict]]) -> dict:
    cid, instances = args_tuple
    paper, fn = CANDIDATE_MAP[cid]
    rows = []
    t_cfg = time.monotonic()
    for inst in instances:
        n = int(inst['n'])
        budget = int(inst['budget'])
        f_star = float(inst['f_star'])
        oracle = SFMOracle(inst)
        t0 = time.monotonic()
        ok = True
        reason = None
        f_hat = None
        err = float(ERROR_CAP)
        queried = 0
        try:
            sess = OracleSession(n=n, budget=budget, raw_eval_fn=oracle.eval_batch)
            fn(sess)
            queried = sess.used
            if queried > budget:
                raise RuntimeError(f'budget exceeded {queried} > {budget}')
            f_hat = float(oracle.eval_mask(sess.best_mask))
            err = float(smoothed_log_error(f_hat, f_star))
        except Exception as exc:
            ok = False
            reason = f'{type(exc).__name__}: {exc}'
        wall_s = round(time.monotonic() - t0, 3)
        rows.append({
            'id': inst['id'],
            'split': inst['split'],
            'family': inst['family'],
            'regime': inst['regime'],
            'n': n,
            'budget': budget,
            'queried': queried,
            'ok': ok,
            'reason': reason,
            'wall_s': wall_s,
            'f_hat': f_hat,
            'f_star': f_star,
            'smoothed_log_error': err,
        })

    agg_all = aggregate(rows)
    agg_sam = aggregate([r for r in rows if r['split'] == 'samples'])
    agg_pub = aggregate([r for r in rows if r['split'] == 'public'])
    tight_e = float(np.mean([r['smoothed_log_error'] for r in rows if r['regime'] == 'tight']))
    mod_e = float(np.mean([r['smoothed_log_error'] for r in rows if r['regime'] == 'moderate']))
    failures = sum(1 for r in rows if not r['ok'])
    max_wall = max((r['wall_s'] for r in rows), default=0.0)
    fam_means = {f: agg_all['families'][f]['mean_smoothed_log_error'] for f in FAMILIES}

    return {
        'id': cid,
        'paper': paper,
        'E60': agg_all['raw_error'],
        'E_samples': agg_sam['raw_error'],
        'E_public': agg_pub['raw_error'],
        'tight': tight_e,
        'moderate': mod_e,
        'families': fam_means,
        'failures': failures,
        'max_wall_s': max_wall,
        'total_wall_s': round(time.monotonic() - t_cfg, 2),
        'rows': rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'sweep_results_public.json')
    args = ap.parse_args()

    samples = json.loads((V4_DIR / 'data/samples/instances.json').read_text())['instances']
    public = json.loads((V4_DIR / 'data/public/instances.json').read_text())['instances']
    instances = samples + public
    assert len(instances) == 60, f'expected 60 public instances, got {len(instances)}'

    jobs = [(cid, instances) for _paper, cid, _fn in CANDIDATES]
    t0 = time.monotonic()
    print(f'Running {len(jobs)} pre-registered configs on {len(instances)} public instances ({args.workers} workers)...', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_eval_one_config, jobs):
            results.append(res)
            f_str = ' '.join(f'{res["families"][f]:.3f}' for f in FAMILIES)
            print(
                f'  [{res["paper"]:6s}] {res["id"]:32s} | E60={res["E60"]:.4f} '
                f'(sam={res["E_samples"]:.4f} pub={res["E_public"]:.4f} t={res["tight"]:.4f} m={res["moderate"]:.4f}) '
                f'| fams=[{f_str}] | fail={res["failures"]} max={res["max_wall_s"]:.2f}s',
                flush=True,
            )

    payload = {
        'task': 'sfm-query-complexity-v4',
        'instances_count': len(instances),
        'families': list(FAMILIES),
        'elapsed_s': round(time.monotonic() - t0, 1),
        'results': results,
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'\nSaved {args.out} in {payload["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
