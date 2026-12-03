"""Generate and verify samples (12), public (48), and private (72) instance sets for memory-convex-opt v2.

Public & private seeds are stored exclusively inside data/{public,private}/seeds.json (excluded from GitHub
mirror by scripts/ops/sync_github.sh); no hidden seeds appear in this script.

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

from mco_core import ERROR_CAP, FAMILIES, ConvexInstance, memory_budget_bytes


def family_params(family: str, variant: int) -> dict:
    v = variant % 6
    if family == 'max_affine_chain':
        return {'decay_end': (0.04, 0.025, 0.06, 0.03, 0.05, 0.02)[v], 'k_extra': (8, 12, 6, 10, 14, 8)[v]}
    if family == 'memory_trap':
        return {'sub_frac': (0.45, 0.50, 0.55, 0.42, 0.52, 0.48)[v],
                'w_sub': (0.70, 0.72, 0.68, 0.74, 0.66, 0.72)[v],
                'rem_decay': (0.02, 0.015, 0.03, 0.025, 0.018, 0.012)[v]}
    if family == 'ill_cond_quad_l1':
        return {'kappa': (1.5e4, 2.5e4, 1.0e4, 3.0e4, 2.0e4, 4.0e4)[v],
                'l1_share': (0.28, 0.32, 0.25, 0.35, 0.30, 0.22)[v]}
    if family == 'max_quadratics':
        return {'k_div': (3, 4, 3, 4, 3, 4)[v], 'c_share': (0.48, 0.52, 0.45, 0.50, 0.54, 0.46)[v]}
    if family == 'hinge_l1_erm':
        return {'cov_min': (0.004, 0.003, 0.006, 0.005, 0.0025, 0.0035)[v],
                'df_t': (3.5, 4.0, 3.0, 4.5, 3.2, 3.8)[v],
                'gamma_l1': (0.08, 0.06, 0.10, 0.07, 0.09, 0.05)[v]}
    if family == 'spectral_pencil':
        return {'m_mat': (24, 24, 28, 24, 28, 24)[v], 'r_mult': (6, 5, 7, 6, 6, 5)[v],
                'coord_min': (0.03, 0.02, 0.04, 0.025, 0.035, 0.02)[v]}
    raise ValueError(family)


def _load_or_draw_base_seed(split: str, out_dir: Path) -> int:
    if split == 'samples':
        return 30_000
    seed_file = out_dir / split / 'seeds.json'
    if seed_file.exists():
        return int(json.loads(seed_file.read_text())['base_seed'])
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    base_seed = int(secrets.randbelow(1_500_000_000) + 100_000_000)
    seed_file.write_text(json.dumps({'split': split, 'base_seed': base_seed}, indent=1) + '\n')
    return base_seed


def build_specs(split: str, out_dir: Path) -> list[dict]:
    if split == 'samples':
        # 12 cases: 6 families x 2 regimes
        configs = [(64, 450, 'tight', 0), (96, 600, 'subquadratic', 1)]
    elif split == 'public':
        # 48 cases from the private distribution (same sizes, family parameters and regimes; fresh seeds): for
        # each family and budget regime, 4 of the 6 private sizes in rotation, so every size appears 8 times
        dt_list = [(64, 500), (80, 600), (96, 650), (128, 800), (160, 900), (192, 1000)]
        configs = {fi: [(*dt_list[s], regime, s) for ri, regime in enumerate(('tight', 'subquadratic'))
                         for s in ((2 * fi + ri + j) % 6 for j in range(4))]
                   for fi in range(len(FAMILIES))}
    elif split == 'private':
        # 72 cases: 6 families x 2 regimes x 6 (d, T) pairs (d in [64..192], T in [500..1000])
        dt_list = [(64, 500), (80, 600), (96, 650), (128, 800), (160, 900), (192, 1000)]
        configs = []
        for idx, (d, T) in enumerate(dt_list):
            configs.append((d, T, 'tight', idx))
            configs.append((d, T, 'subquadratic', idx))
    else:
        raise ValueError(split)

    base_seed = _load_or_draw_base_seed(split, out_dir)
    specs = []
    for fi, fam in enumerate(FAMILIES):
        for ci, (d, T, regime, var) in enumerate(configs[fi] if isinstance(configs, dict) else configs):
            M_bytes = memory_budget_bytes(d, regime)
            seed = base_seed + fi * 10_007 + ci * 353
            cid = f'{split[:3]}-{fam[:4]}-d{d}T{T}-{regime[0]}{ci:02d}'
            specs.append({
                'id': cid,
                'split': split,
                'family': fam,
                'regime': regime,
                'd': d,
                'T': T,
                'M_bytes': M_bytes,
                'seed': seed,
                **family_params(fam, var),
            })
    return specs


def _verify_one(spec: dict) -> dict:
    t0 = time.monotonic()
    inst = ConvexInstance(spec)
    # Exact optimality check at x*
    f_star, _ = inst.oracle(inst.x_star)
    assert abs(f_star) < 1e-11, f'{spec["id"]}: F(x*)={f_star}'
    assert inst.f_init > 1e-3, f'{spec["id"]}: degenerate F(0)={inst.f_init}'
    # Verify non-negativity and 1-Lipschitzness at 30 random points in B_2^d
    rng = np.random.default_rng(spec['seed'] + 999)
    max_g = 0.0
    for _ in range(30):
        x = rng.standard_normal(spec['d'])
        x = x / np.linalg.norm(x) * rng.uniform(0.0, 1.0)
        f, g = inst.oracle(x)
        assert f >= -1e-10, f'{spec["id"]}: negative f={f}'
        max_g = max(max_g, float(np.linalg.norm(g)))
    assert max_g <= 1.0 + 1e-6, f'{spec["id"]}: Lipschitz violated max ||g||_2={max_g}'
    return {
        **spec,
        'instance_sha256': inst.instance_sha256,
        'f_init': float(inst.f_init),
        'max_checked_grad': round(max_g, 5),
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
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_verify_one, specs))
        out_path = args.out_dir / split / 'instances.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'task': 'memory-convex-opt-v2',
            'split': split,
            'error_cap': ERROR_CAP,
            'count': len(rows),
            'instances': rows,
        }
        out_path.write_text(json.dumps(payload, indent=1) + '\n')
        print(f'wrote {out_path} ({len(rows)} cases, max ||g||={max(r["max_checked_grad"] for r in rows):.4f}, '
              f'min f0={min(r["f_init"] for r in rows):.4f}) in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
