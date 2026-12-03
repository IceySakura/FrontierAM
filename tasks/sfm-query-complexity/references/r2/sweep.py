#!/usr/bin/env python3
"""Pre-registered tier-ordered sweep on the 60 public instances for sfm-query-complexity v3 (r2).

Writes one JSON per config to var/r2-validate/sfm/<config_id>.json and updates
var/r2-validate/sfm/summary.json as each config completes.
Uses at most 2 worker processes with single-threaded BLAS (must be invoked inside a grade lease).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

REPO_ROOT = Path(__file__).resolve().parents[4]
SFM_GEN_DIR = REPO_ROOT / 'tasks' / 'sfm-query-complexity' / 'versions' / 'v3' / 'generation'
R2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SFM_GEN_DIR))
sys.path.insert(0, str(R2_DIR))

import numpy as np
import sfm_core
from candidates import CANDIDATES, CANDIDATE_MAP, OracleSession

SAMPLES_PATH = REPO_ROOT / 'tasks' / 'sfm-query-complexity' / 'versions' / 'v3' / 'data' / 'samples' / 'instances.json'
PUBLIC_PATH = REPO_ROOT / 'tasks' / 'sfm-query-complexity' / 'versions' / 'v3' / 'data' / 'public' / 'instances.json'
OUT_DIR = REPO_ROOT / 'var' / 'r2-validate' / 'sfm'

TIER_ORDER = ('anchor', 'T1', 'T2', 'T3', 'T4', 'T5')
CST = dt.timezone(dt.timedelta(hours=8))

# Worker-local oracle cache (built once per worker process)
_WORKER_SPECS: dict[str, dict] = {}
_WORKER_ORACLES: dict[str, sfm_core.SFMOracle] = {}


def _init_worker(specs: list[dict]) -> None:
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    global _WORKER_SPECS, _WORKER_ORACLES
    _WORKER_SPECS = {s['id']: s for s in specs}
    _WORKER_ORACLES = {s['id']: sfm_core.SFMOracle(s) for s in specs}


def _eval_one_case(args: tuple[str, str]) -> dict:
    cid, inst_id = args
    spec = _WORKER_SPECS[inst_id]
    oracle = _WORKER_ORACLES[inst_id]
    _tier, fn = CANDIDATE_MAP[cid]
    n = int(spec['n'])
    budget = int(spec['budget'])
    f_star = float(spec['f_star'])

    t0 = time.perf_counter()
    try:
        sess = OracleSession(n=n, budget=budget, raw_eval_fn=oracle.eval_batch)
        fn(sess)
        wall_s = time.perf_counter() - t0
        if sess.used > budget:
            raise RuntimeError(f'budget exceeded: {sess.used} > {budget}')
        best_mask = np.asarray(sess.best_mask, dtype=np.bool_)
        if best_mask.shape != (n,):
            raise RuntimeError(f'invalid best_mask shape {best_mask.shape}')
        f_hat = float(oracle.eval_mask(best_mask))
        if not math.isfinite(f_hat):
            raise RuntimeError(f'non-finite f_hat={f_hat}')
        err = float(sfm_core.smoothed_log_error(f_hat, f_star))
        return {
            'id': inst_id,
            'split': spec['split'],
            'family': spec['family'],
            'regime': spec['regime'],
            'n': n,
            'budget': budget,
            'used': int(sess.used),
            'cache_size': int(len(sess.cache)),
            'ok': True,
            'f_hat': f_hat,
            'f_star': f_star,
            'smoothed_log_error': err,
            'wall_s': float(wall_s),
            'error_msg': None,
        }
    except Exception as exc:
        wall_s = time.perf_counter() - t0
        return {
            'id': inst_id,
            'split': spec['split'],
            'family': spec['family'],
            'regime': spec['regime'],
            'n': n,
            'budget': budget,
            'used': -1,
            'cache_size': 0,
            'ok': False,
            'f_hat': float('nan'),
            'f_star': f_star,
            'smoothed_log_error': float(sfm_core.ERROR_CAP),
            'wall_s': float(wall_s),
            'error_msg': f'{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}',
        }


def _summarize_rows(cid: str, tier: str, rows: list[dict], wall_total_s: float) -> dict:
    agg60 = sfm_core.aggregate(rows)
    agg_sam = sfm_core.aggregate([r for r in rows if r['split'] == 'samples'])
    agg_pub = sfm_core.aggregate([r for r in rows if r['split'] == 'public'])

    fam_means = {
        fam: round(agg60['families'][fam]['mean_smoothed_log_error'], 6)
        for fam in sfm_core.FAMILIES
    }
    tight_mean = float(np.mean([
        agg60['families'][fam]['regimes']['tight'] for fam in sfm_core.FAMILIES
    ]))
    mod_mean = float(np.mean([
        agg60['families'][fam]['regimes']['moderate'] for fam in sfm_core.FAMILIES
    ]))
    failures = sum(1 for r in rows if not r['ok'])
    max_wall_s = max((float(r['wall_s']) for r in rows), default=0.0)
    mean_used_frac = float(np.mean([
        r['used'] / r['budget'] for r in rows if r['ok'] and r['budget'] > 0
    ])) if any(r['ok'] for r in rows) else 0.0
    eligible = (tier != 'anchor') and (failures == 0) and (max_wall_s <= 15.0)

    return {
        'config_id': cid,
        'tier': tier,
        'eligible': eligible,
        'E60': float(agg60['raw_error']),
        'E_samples': float(agg_sam['raw_error']),
        'E_public': float(agg_pub['raw_error']),
        'tight': tight_mean,
        'moderate': mod_mean,
        'families': fam_means,
        'failures': failures,
        'max_wall_s': max_wall_s,
        'mean_used_frac': mean_used_frac,
        'sweep_wall_s': float(wall_total_s),
        'timestamp_cst': dt.datetime.now(CST).strftime('%Y-%m-%d %H:%M:%S CST'),
    }


def _past_deadline(deadline_hhmm: str) -> bool:
    hh, mm = (int(x) for x in deadline_hhmm.split(':'))
    now = dt.datetime.now(CST)
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return now >= target


def load_public_60() -> list[dict]:
    sam = json.loads(SAMPLES_PATH.read_text())['instances']
    pub = json.loads(PUBLIC_PATH.read_text())['instances']
    specs = sam + pub
    assert len(sam) == 12 and len(pub) == 48 and len(specs) == 60, (len(sam), len(pub))
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2, help='Worker processes (max 2)')
    ap.add_argument('--tiers', nargs='*', default=list(TIER_ORDER), help='Tiers to evaluate in order')
    ap.add_argument('--force', action='store_true', help='Re-evaluate configs with existing JSON')
    ap.add_argument('--deadline', default='20:45', help='Stop before starting a new tier at HH:MM CST')
    args = ap.parse_args()

    workers = max(1, min(2, int(args.workers)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = load_public_60()
    inst_ids = [s['id'] for s in specs]

    by_tier: dict[str, list[str]] = {t: [] for t in TIER_ORDER}
    for tier, cid, _fn in CANDIDATES:
        by_tier[tier].append(cid)

    summaries: dict[str, dict] = {}
    # Load any already-saved per-config JSONs so summary stays complete
    for _tier, cid, _fn in CANDIDATES:
        p = OUT_DIR / f'{cid}.json'
        if p.exists():
            data = json.loads(p.read_text())
            summaries[cid] = data['summary']

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(specs,)) as ex:
        for tier in TIER_ORDER:
            if tier not in args.tiers:
                continue
            if _past_deadline(args.deadline):
                print(f'[DEADLINE {args.deadline} CST reached] Stopping before tier {tier}.', flush=True)
                break
            print(f'=== Tier {tier} ({len(by_tier[tier])} configs) ===', flush=True)
            for cid in by_tier[tier]:
                out_path = OUT_DIR / f'{cid}.json'
                if out_path.exists() and not args.force:
                    s = summaries[cid]
                    print(
                        f'  [cached] {cid:30s} E60={s["E60"]:.4f} '
                        f'(T={s["tight"]:.4f} M={s["moderate"]:.4f}) '
                        f'fail={s["failures"]} max_s={s["max_wall_s"]:.2f}',
                        flush=True,
                    )
                    continue

                t0 = time.perf_counter()
                rows = list(ex.map(_eval_one_case, [(cid, iid) for iid in inst_ids]))
                wall_total = time.perf_counter() - t0
                summary = _summarize_rows(cid, tier, rows, wall_total)
                summaries[cid] = summary

                out_path.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))
                (OUT_DIR / 'summary.json').write_text(json.dumps({
                    'updated_cst': dt.datetime.now(CST).strftime('%Y-%m-%d %H:%M:%S CST'),
                    'count': len(summaries),
                    'results': [summaries[c] for _, c, _ in CANDIDATES if c in summaries],
                }, indent=2))

                fams = summary['families']
                print(
                    f'  {cid:30s} E60={summary["E60"]:.4f} '
                    f'(sam={summary["E_samples"]:.4f} pub={summary["E_public"]:.4f} '
                    f'T={summary["tight"]:.4f} M={summary["moderate"]:.4f}) '
                    f'fail={summary["failures"]} max_s={summary["max_wall_s"]:.2f} '
                    f'tot_s={wall_total:.1f} '
                    f'gc={fams["graph_cut"]:.3f} hg={fams["hypergraph_cut"]:.3f} '
                    f'cf={fams["coverage_fl"]:.3f} ld={fams["logdet_dpp"]:.3f} '
                    f'sc={fams["smooth_concave"]:.3f} cg={fams["cgjs_layered"]:.3f}',
                    flush=True,
                )

    print('Sweep complete.', flush=True)


if __name__ == '__main__':
    main()
