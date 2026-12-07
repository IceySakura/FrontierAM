#!/usr/bin/env python3
"""Pre-registered r3 strong-reference sweep for memory-convex-opt v3.

Re-uses the solver implementations of ../r2/sweep.py verbatim (same `F6_level` family, same
`run_stateless_instance` byte-exact harness) but:
  - evaluates on the v3 instances (12 samples + 48 public = 60), and
  - restricts the candidate grid to the parameter grid of the chosen reference paper
    (Lemarechal, Nemirovskii & Nesterov, Math. Program. 69 (1995) 111-147), per SELECTION.md.

Usage: python3 sweep.py [--workers 2] [--self-test]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

# v3 instance code must win over v2's: register it under the name `mco_core` before importing r2's sweep.
sys.path.insert(0, str(ROOT / 'tasks/memory-convex-opt/versions/v3/generation'))
import mco_core  # noqa: E402
assert mco_core.EPS_FLOOR == 1e-10 and 'maxq' in mco_core.FAMILIES, 'v3 mco_core not picked up'

_spec = importlib.util.spec_from_file_location('sweep_r2', ROOT / 'tasks/memory-convex-opt/references/r2/sweep.py')
sweep_r2 = importlib.util.module_from_spec(_spec)
sys.modules['sweep_r2'] = sweep_r2
_spec.loader.exec_module(sweep_r2)
assert sweep_r2.ConvexInstance is mco_core.ConvexInstance, 'r2 sweep bound a different mco_core'

# Section 2 of SELECTION.md: the reference paper's own parameter grid.
KEEP_FAMILY = 'F6_level'
WEAK_ID = 'B0_weak_sg'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()

    full_grid = sweep_r2.build_grid()
    grid = [c for c in full_grid if c['id'] == WEAK_ID or c.get('family') == KEEP_FAMILY]
    candidates = [c for c in grid if c['id'] != WEAK_ID]
    assert len(candidates) == 22, f'expected the 22 pre-registered LNN configs, got {len(candidates)}'

    if args.self_test:
        toy_grid = grid
        sweep_r2.build_grid = lambda: toy_grid  # type: ignore[assignment]
        sweep_r2.run_self_test()
        return

    data_dir = ROOT / 'tasks/memory-convex-opt/versions/v3/data'
    specs = (json.loads((data_dir / 'samples/instances.json').read_text())['instances']
             + json.loads((data_dir / 'public/instances.json').read_text())['instances'])
    assert len(specs) == 60, len(specs)

    workers = max(1, min(args.workers, 2))
    t0 = time.perf_counter()
    print(f'Sweeping {len(grid)} configs ({len(candidates)} LNN candidates + weak) '
          f'across 60 v3 public instances ({workers} workers)...', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=sweep_r2._init_worker, initargs=(specs,)) as pool:
        for idx, res in enumerate(pool.map(sweep_r2._eval_cfg, grid), 1):
            results.append(res)
            print(f"[{idx:2d}/{len(grid)}] {res['id']:30s} | E60={res['E_60']:.4f} "
                  f"(tight={res['tight']:.4f}, subq={res['subquadratic']:.4f}, pub48={res['E_pub48']:.4f}) "
                  f"| fail={res['failures']} max={res['max_case_s']:.2f}s", flush=True)

    weak = next(r for r in results if r['id'] == WEAK_ID)
    cands = [r for r in results if r['id'] != WEAK_ID]
    valid = [r for r in cands if r['failures'] == 0 and r['max_case_s'] <= 15.0]

    # Section 3 tie-break: float32 < int16 < float64; pair_agg < full_agg; 6A < 6B.
    q_rank = {'float32': 0, 'int16': 1, 'float64': 2}
    def tie_key(r):
        cfg = r['cfg']
        return (q_rank.get(cfg.get('quant'), 3),
                0 if cfg.get('agg', 'pair_agg') == 'pair_agg' else 1,
                0 if cfg.get('ref_mode') == 'x_t' else 1,
                r['id'])
    ranked = sorted(valid, key=lambda r: r['E_60'])
    best_e = ranked[0]['E_60'] if ranked else float('inf')
    winner = sorted([r for r in ranked if r['E_60'] - best_e < 1e-4], key=tie_key)[0] if ranked else None

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")
    print(f"Weak SG (0 pt): E_60={weak['E_60']:.4f} (sam12={weak['E_sam12']:.4f}, pub48={weak['E_pub48']:.4f})")
    print(f"Valid candidates: {len(valid)}/{len(cands)}")
    print('\nTop 10:')
    for i, r in enumerate(ranked[:10], 1):
        print(f"  {i:2d}. E_60={r['E_60']:.4f} (sam12={r['E_sam12']:.4f}, pub48={r['E_pub48']:.4f}, "
              f"tight={r['tight']:.4f}, subq={r['subquadratic']:.4f}, max={r['max_case_s']:.2f}s) | {r['id']}")
    if winner:
        print(f"\nSelected by the pre-registered rule: {winner['id']}  E_60={winner['E_60']:.4f}")
        print('  per family: ' + '  '.join(f"{f}={winner['families'][f]['mean']:.3f}" for f in mco_core.FAMILIES))

    out = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out.write_text(json.dumps({
        'meta': {'task': 'memory-convex-opt-v3',
                 'selection_doc': 'tasks/memory-convex-opt/references/r3/SELECTION.md',
                 'reference_paper': 'Lemarechal, Nemirovskii & Nesterov, Math. Program. 69 (1995) 111-147',
                 'n_instances': len(specs), 'n_candidates': len(cands), 'n_valid': len(valid),
                 'eps_floor': mco_core.EPS_FLOOR, 'error_cap': mco_core.ERROR_CAP,
                 'wall_s': round(time.perf_counter() - t0, 2)},
        'weak': weak, 'winner': winner, 'ranked': ranked,
    }, indent=1) + '\n')
    print(f'Saved {out}', flush=True)


if __name__ == '__main__':
    main()
