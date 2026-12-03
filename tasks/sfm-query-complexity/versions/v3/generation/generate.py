"""Generate and certify samples (12), public (48), and private (72) splits for sfm-query-complexity v1.

Public & private base seeds are stored exclusively inside data/{public,private}/seeds.json
(excluded from public GitHub mirrors by scripts/ops/sync_github.sh); ZERO hidden seeds appear in this script.

Every instance is offline-certified with:
  - exact global optimum f* (dual_gap <= 1e-6 * |f*|) via max-flow or QR-stabilized Fujishige-Wolfe MNP
  - f(empty) == 0, f(V) == 0, elim_count == 0 (100% of singletons and co-singletons non-eliminable)
  - random-pair submodularity check (viol <= 1e-8)
  - canonical bit-exact instance_sha256 verified at grading startup

Usage: python3 generate.py [--out-dir DATA_DIR] [--splits samples public private] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

from sfm_core import ERROR_CAP, FAMILIES, TAU, SFMOracle, budget_for, certify_instance


def family_params(family: str, variant: int) -> dict:
    v = variant % 6
    if family == 'graph_cut':
        return {
            'n_blocks': (12, 16, 14, 16, 12, 16)[v],
            'scale_span': (22.0, 25.0, 30.0, 20.0, 28.0, 18.0)[v],
            'frust_frac': (0.30, 0.33, 0.28, 0.35, 0.31, 0.29)[v],
            'bridge_mult': (1.0, 1.25, 0.85, 1.15, 0.95, 1.35)[v],
        }
    if family == 'hypergraph_cut':
        return {
            'n_blocks': (12, 16, 14, 16, 12, 16)[v],
            'scale_span': (22.0, 25.0, 30.0, 20.0, 28.0, 18.0)[v],
            'frust_frac': (0.30, 0.33, 0.28, 0.35, 0.31, 0.29)[v],
            'max_edge': (8, 9, 10, 8, 9, 10)[v],
        }
    if family == 'coverage_fl':
        return {
            'n_blocks': (12, 16, 14, 16, 12, 16)[v],
            'scale_span': (22.0, 25.0, 30.0, 20.0, 28.0, 18.0)[v],
            'cross_mult': (0.85, 1.0, 1.15, 0.90, 1.10, 0.80)[v],
            'decoy_shift': (0.08, 0.10, 0.06, 0.11, 0.09, 0.07)[v],
        }
    if family == 'logdet_dpp':
        return {
            'n_blocks': (10, 12, 12, 10, 12, 10)[v],
            'r_tot': (64, 72, 70, 60, 74, 64)[v],
            'scale_span': (10.0, 11.5, 13.0, 9.5, 12.0, 10.5)[v],
            'c0': (1.20, 1.25, 1.30, 1.18, 1.25, 1.32)[v],
            'frust_frac': (0.24, 0.26, 0.28, 0.22, 0.25, 0.27)[v],
        }
    if family == 'smooth_concave':
        return {
            'n_blocks': (12, 16, 14, 16, 12, 16)[v],
            'scale_span': (22.0, 25.0, 30.0, 20.0, 28.0, 18.0)[v],
            'gamma_sharp': (0.16, 0.18, 0.14, 0.20, 0.15, 0.22)[v],
            'frust_frac': (0.24, 0.26, 0.28, 0.22, 0.25, 0.27)[v],
        }
    if family == 'cgjs_layered':
        return {
            'n_layers': (10, 12, 14, 12, 10, 14)[v],
            'scale_span': (18.0, 22.0, 26.0, 20.0, 24.0, 16.0)[v],
            'gate_mult': (1.0, 1.2, 0.9, 1.15, 0.85, 1.25)[v],
            'frust_frac': (0.28, 0.30, 0.32, 0.26, 0.31, 0.29)[v],
        }
    raise ValueError(f'unknown family {family!r}')


def _load_or_draw_base_seed(split: str, out_dir: Path) -> int:
    if split == 'samples':
        return 40_000
    seed_file = out_dir / split / 'seeds.json'
    if seed_file.exists():
        return int(json.loads(seed_file.read_text())['base_seed'])
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    base_seed = int(secrets.randbelow(1_500_000_000) + 100_000_000)
    seed_file.write_text(json.dumps({'split': split, 'base_seed': base_seed}, indent=1) + '\n')
    return base_seed


def build_specs(split: str, out_dir: Path) -> list[dict]:
    if split == 'samples':
        # 12 cases: 6 families x 2 regimes (n=192 tight, n=240 moderate)
        configs = [
            (192, 'tight', 0),
            (240, 'moderate', 1),
        ]
    elif split == 'public':
        # 48 cases from the private distribution (same sizes, family parameters and regimes; fresh seeds): for
        # each family and budget regime, 4 of the 6 private sizes in rotation, so every size appears 8 times
        n_list = [160, 200, 240, 288, 320, 384]
        configs = {fi: [(n_list[s], regime, s) for ri, regime in enumerate(('tight', 'moderate'))
                         for s in ((2 * fi + ri + j) % 6 for j in range(4))]
                   for fi in range(len(FAMILIES))}
    elif split == 'private':
        # 72 cases: 6 families x 2 regimes x 6 sizes n in [160, 200, 240, 288, 320, 384]
        n_list = [160, 200, 240, 288, 320, 384]
        configs = []
        for idx, n_val in enumerate(n_list):
            configs.append((n_val, 'tight', idx))
            configs.append((n_val, 'moderate', idx))
    else:
        raise ValueError(f'unknown split {split!r}')

    base_seed = _load_or_draw_base_seed(split, out_dir)
    specs = []
    for fi, fam in enumerate(FAMILIES):
        for ci, (n_val, regime, var) in enumerate(configs[fi] if isinstance(configs, dict) else configs):
            Q = budget_for(n_val, regime)
            seed = base_seed + fi * 10_009 + ci * 359
            cid = f'{split[:3]}-{fam[:4]}-n{n_val}-{regime[0]}{ci:02d}'
            specs.append({
                'id': cid,
                'split': split,
                'family': fam,
                'regime': regime,
                'n': n_val,
                'budget': Q,
                'seed': seed,
                **family_params(fam, var),
            })
    return specs


def _generate_and_certify_one(spec: dict) -> dict:
    t0 = time.monotonic()
    oracle = SFMOracle(spec)
    cert = certify_instance(oracle)
    return {
        **spec,
        'instance_sha256': oracle.instance_sha256,
        'f_star': cert['f_star'],
        'f_empty': cert['f_empty'],
        'f_all': cert['f_all'],
        'opt_size': cert['opt_size'],
        'opt_frac': cert['opt_frac'],
        'dual_gap': cert['dual_gap'],
        'rel_dual_gap': cert['rel_dual_gap'],
        'elim_count': cert['elim_count'],
        'max_submod_viol': cert['max_submod_viol'],
        'mnp_iters': cert['mnp_iters'],
        'gen_s': round(time.monotonic() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--splits', nargs='+', default=['samples', 'public', 'private'],
                        choices=('samples', 'public', 'private'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    for split in args.splits:
        t0 = time.monotonic()
        specs = build_specs(split, args.out_dir)
        print(f'Generating {split}: {len(specs)} cases with {args.workers} workers...', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_generate_and_certify_one, specs))
        out_path = args.out_dir / split / 'instances.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'task': 'sfm-query-complexity-v1',
            'split': split,
            'tau': TAU,
            'error_cap': ERROR_CAP,
            'count': len(rows),
            'instances': rows,
        }
        out_path.write_text(json.dumps(payload, indent=1) + '\n')
        max_rel_gap = max(r['rel_dual_gap'] for r in rows)
        max_elim = max(r['elim_count'] for r in rows)
        max_viol = max(r['max_submod_viol'] for r in rows)
        min_frac = min(r['opt_frac'] for r in rows)
        max_frac = max(r['opt_frac'] for r in rows)
        max_gen = max(r['gen_s'] for r in rows)
        print(
            f'  wrote {out_path} ({len(rows)} cases, max_rel_gap={max_rel_gap:.2e}, '
            f'max_elim={max_elim}, max_viol={max_viol:.2e}, |S*|/n in [{min_frac:.3f},{max_frac:.3f}], '
            f'max_gen={max_gen:.2f}s) in {time.monotonic() - t0:.1f}s',
            flush=True,
        )


if __name__ == '__main__':
    main()
