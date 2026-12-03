#!/usr/bin/env python3
"""Sweep harness for galerkin-amg v2 r2 strong reference selection on the 60 public instances.

Evaluates pre-registered candidate configurations on the 12 sample + 48 public instances using
`amg_core.evaluate_hierarchy` in-process, caching regenerated matrices for speed, and writing one
JSON result file per configuration to `var/r2-validate/amg/<config>.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[4]
AMG_GEN_DIR = REPO_ROOT / 'tasks' / 'galerkin-amg' / 'versions' / 'v2' / 'generation'
if str(AMG_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(AMG_GEN_DIR))
R2_DIR = Path(__file__).resolve().parent
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

import amg_core
import candidates

SAMPLES_JSON = REPO_ROOT / 'tasks' / 'galerkin-amg' / 'versions' / 'v2' / 'data' / 'samples' / 'instances.json'
PUBLIC_JSON = REPO_ROOT / 'tasks' / 'galerkin-amg' / 'versions' / 'v2' / 'data' / 'public' / 'instances.json'
SAMPLES_NPZ_DIR = REPO_ROOT / 'tasks' / 'galerkin-amg' / 'versions' / 'v2' / 'data' / 'samples' / 'npz'
OUT_DIR = REPO_ROOT / 'var' / 'r2-validate' / 'amg'
CACHE_DIR = OUT_DIR / 'instance_cache'

FAMILY_ORDER = [
    'aniso_swirl_2d',
    'cutcell_neumann_2d',
    'jump_coeff_3d',
    'spe10_channel_2d',
    'stretched_graded_2d',
    'swcddm_hubs_graph',
]


def _parse_cpuset(cpuset_str: str) -> list[int]:
    cpus: list[int] = []
    for part in cpuset_str.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-', 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _pin_worker(worker_idx: int) -> None:
    cpuset = os.environ.get('LEASE_CPUSET', '').strip()
    if not cpuset:
        return
    cpus = _parse_cpuset(cpuset)
    if not cpus:
        return
    try:
        # Pin each worker to a single CPU if >=2 CPUs available, else full lease cpuset
        if len(cpus) >= 2:
            os.sched_setaffinity(0, {cpus[worker_idx % len(cpus)]})
        else:
            os.sched_setaffinity(0, set(cpus))
    except OSError:
        pass


def load_all_60_specs() -> list[dict[str, Any]]:
    with open(SAMPLES_JSON, 'r', encoding='utf-8') as f:
        s_data = json.load(f)
    with open(PUBLIC_JSON, 'r', encoding='utf-8') as f:
        p_data = json.load(f)
    specs = list(s_data['instances']) + list(p_data['instances'])
    assert len(specs) == 60, f'Expected 60 public instances, got {len(specs)}'
    return specs


def ensure_instance_cached(spec: dict[str, Any]) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    inst_id = str(spec['id'])
    # Check if sample npz already exists
    if spec.get('split') == 'samples':
        sample_npz = SAMPLES_NPZ_DIR / f'{inst_id}.npz'
        if sample_npz.exists():
            return sample_npz
    cache_path = CACHE_DIR / f'{inst_id}.npz'
    if cache_path.exists():
        return cache_path
    A = amg_core.generate_instance(spec)
    sha = amg_core.csr_sha256(A)
    expected_sha = spec.get('matrix_sha256')
    if expected_sha and sha != expected_sha:
        raise RuntimeError(f'SHA mismatch for {inst_id}: got {sha}, expected {expected_sha}')
    amg_core.save_input_npz(
        cache_path,
        A,
        n_coarse_max=int(spec['n_coarse_max']),
        gamma_max=float(spec['gamma_max']),
        time_limit_s=30.0,
    )
    return cache_path


def _eval_one_instance(args: tuple[str, dict[str, Any], str, int]) -> dict[str, Any]:
    config_name, spec, npz_path, worker_idx = args
    _pin_worker(worker_idx)
    A0, n_coarse_max, gamma_max, _ = amg_core.load_input_npz(npz_path)

    t0 = time.perf_counter()
    try:
        out_dict = candidates.solve_config(config_name, A0, n_coarse_max, gamma_max)
        solve_s = time.perf_counter() - t0
    except Exception as exc:
        solve_s = time.perf_counter() - t0
        return {
            'id': spec['id'],
            'split': spec['split'],
            'family': spec['family'],
            'regime': spec['regime'],
            'gamma_max': gamma_max,
            'n': int(A0.shape[0]),
            'nnz': int(A0.nnz),
            'solve_s': float(solve_s),
            'eval_s': 0.0,
            'ok': False,
            'reason': f'solver exception: {exc}',
            'log10_kappa': float(amg_core.ERROR_CAP),
            'kappa': None,
            'cycle_complexity': None,
            'op_complexity': None,
            'num_levels': None,
            'n_coarse': None,
        }

    t1 = time.perf_counter()
    ev = amg_core.evaluate_hierarchy(
        A0,
        out_dict,
        n_coarse_max=n_coarse_max,
        gamma_max=gamma_max,
        max_iters=200,
        tol=1e-3,
        lanczos_seed=12345,
    )
    eval_s = time.perf_counter() - t1

    return {
        'id': spec['id'],
        'split': spec['split'],
        'family': spec['family'],
        'regime': spec['regime'],
        'gamma_max': gamma_max,
        'n': int(A0.shape[0]),
        'nnz': int(A0.nnz),
        'solve_s': float(solve_s),
        'eval_s': float(eval_s),
        'ok': bool(ev['ok']),
        'reason': ev['reason'],
        'log10_kappa': float(ev['log10_kappa']),
        'kappa': ev['kappa'],
        'lmin': ev['lmin'],
        'lmax': ev['lmax'],
        'cycle_complexity': ev['cycle_complexity'],
        'op_complexity': ev['op_complexity'],
        'num_levels': ev['num_levels'],
        'n_coarse': ev['n_coarse'],
    }


def evaluate_config(
    config_name: str,
    specs: list[dict[str, Any]],
    npz_paths: list[Path],
    workers: int = 2,
    force: bool = False,
) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f'{config_name}.json'
    if out_path.exists() and not force:
        with open(out_path, 'r', encoding='utf-8') as f:
            res = json.load(f)
        _print_summary(res, cached=True)
        return res

    t_start = time.perf_counter()
    tasks = [
        (config_name, spec, str(npz_path), idx % max(workers, 1))
        for idx, (spec, npz_path) in enumerate(zip(specs, npz_paths))
    ]
    if workers <= 1:
        rows = [_eval_one_instance(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_eval_one_instance, tasks))

    agg60 = amg_core.aggregate(rows)
    rows_samples = [r for r in rows if r['split'] == 'samples']
    rows_public = [r for r in rows if r['split'] == 'public']
    agg_samples = amg_core.aggregate(rows_samples) if rows_samples else None
    agg_public = amg_core.aggregate(rows_public) if rows_public else None

    failures = sum(0 if r['ok'] else 1 for r in rows)
    solve_times = [float(r['solve_s']) for r in rows]
    max_solve_s = max(solve_times) if solve_times else 0.0
    mean_solve_s = float(np.mean(solve_times)) if solve_times else 0.0
    total_wall_s = time.perf_counter() - t_start
    eligible = (failures == 0) and (max_solve_s <= 15.0)

    res: dict[str, Any] = {
        'config': config_name,
        'n_instances': len(rows),
        'E60': float(agg60['raw_error']),
        'E_samples': float(agg_samples['raw_error']) if agg_samples else None,
        'E_public': float(agg_public['raw_error']) if agg_public else None,
        'families': agg60['families'],
        'failures': int(failures),
        'max_solve_s': float(max_solve_s),
        'mean_solve_s': float(mean_solve_s),
        'total_wall_s': float(total_wall_s),
        'eligible': bool(eligible),
        'rows': rows,
    }
    tmp_path = out_path.with_suffix('.json.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    tmp_path.replace(out_path)
    _print_summary(res, cached=False)
    return res


def _print_summary(res: dict[str, Any], cached: bool = False) -> None:
    fam_str = ' '.join(
        f'{fam[:4]}={res["families"][fam]["mean_log10_kappa"]:.3f}'
        for fam in FAMILY_ORDER
        if fam in res['families']
    )
    tag = '[cached]' if cached else f'[{res["total_wall_s"]:.1f}s]'
    print(
        f'{res["config"]:24s} E60={res["E60"]:.4f} '
        f'(sam={res["E_samples"]:.4f} pub={res["E_public"]:.4f}) '
        f'fail={res["failures"]} max_t={res["max_solve_s"]:.2f}s '
        f'elig={res["eligible"]} | {fam_str} {tag}',
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Sweep r2 AMG candidates on 60 public instances.')
    parser.add_argument('--tier', action='append', default=[], help='Tier name (anchors, tier1, tier2, tier3, tier4)')
    parser.add_argument('--config', action='append', default=[], help='Specific config name(s)')
    parser.add_argument('--workers', type=int, default=2, help='Max worker processes (<= 2)')
    parser.add_argument('--force', action='store_true', help='Re-evaluate even if output JSON exists')
    parser.add_argument('--limit', type=int, default=0, help='Optional limit on number of instances (smoke test only)')
    args = parser.parse_args()

    workers = max(1, min(int(args.workers), 2))
    selected: list[str] = []
    for t in args.tier:
        if t not in candidates.TIER_MAP:
            raise SystemExit(f'Unknown tier {t!r}; available: {list(candidates.TIER_MAP)}')
        for name in candidates.TIER_MAP[t]:
            if name not in selected:
                selected.append(name)
    for c in args.config:
        if c not in selected:
            selected.append(c)
    if not selected:
        selected = candidates.list_configs()

    specs = load_all_60_specs()
    if args.limit > 0:
        specs = specs[: args.limit]

    t0 = time.perf_counter()
    npz_paths = [ensure_instance_cached(s) for s in specs]
    print(f'Prepared {len(specs)} instances in {time.perf_counter() - t0:.1f}s (workers={workers})', flush=True)

    for name in selected:
        if args.limit > 0:
            # Smoke test: do not overwrite full 60-instance JSON
            tasks = [(name, s, str(p), i % workers) for i, (s, p) in enumerate(zip(specs, npz_paths))]
            rows = [_eval_one_instance(t) for t in tasks]
            fails = [r for r in rows if not r['ok']]
            e_mean = float(np.mean([r['log10_kappa'] for r in rows]))
            max_t = max(r['solve_s'] for r in rows)
            print(f'[SMOKE {len(rows)}] {name:24s} mean_e={e_mean:.4f} fail={len(fails)} max_t={max_t:.2f}s', flush=True)
            for fr in fails:
                print(f'   FAIL {fr["id"]}: {fr["reason"]}', flush=True)
        else:
            evaluate_config(name, specs, npz_paths, workers=workers, force=args.force)


if __name__ == '__main__':
    main()
