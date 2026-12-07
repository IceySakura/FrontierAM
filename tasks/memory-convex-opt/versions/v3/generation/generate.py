"""Generate and verify samples (12), public (48), and private (72) instance sets for memory-convex-opt v2.

Public & private seeds are stored exclusively inside data/{public,private}/seeds.json (excluded from GitHub
mirror by scripts/ops/sync_github.sh); no hidden seeds appear in this script.

Usage: python3 generate.py [--out-dir DATA_DIR] [--splits samples public private] [--workers 4]
"""
from __future__ import annotations

import argparse
import math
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
    """Instance parameters per family.

    The five Haarala-Miettinen-Makela / Karmitsa problems are fully specified by (d, z*, Q, x*); the
    only per-instance freedom is the hidden rotation and translation drawn from the seed, exactly as
    in the published formulation. Only the published hard construction (memory_barrier) carries
    structural parameters, kept inside the range used by the memory lower-bound literature.
    """
    v = variant % 6
    if family in ('maxq', 'mxhilb', 'chained_lq', 'chained_cb3_i', 'chained_cb3_ii'):
        return {}
    if family == 'memory_barrier':
        return {'sub_frac': (0.45, 0.50, 0.55, 0.42, 0.52, 0.48)[v],
                'w_sub': (0.70, 0.72, 0.68, 0.74, 0.66, 0.72)[v],
                'chain_decay': (0.02, 0.015, 0.03, 0.025, 0.018, 0.012)[v]}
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
    # Exact optimality at the hidden x* (the published problem's minimiser, translated)
    f_star, _ = inst.oracle(inst.x_star)
    assert abs(f_star) < 1e-10, f'{spec["id"]}: F(x*)={f_star}'
    assert inst.f_init > 1e-4, f'{spec["id"]}: degenerate F(0)={inst.f_init}'

    rng = np.random.default_rng(spec['seed'] + 999)
    pts = []
    for _ in range(60):
        x = rng.standard_normal(spec['d'])
        x = x / np.linalg.norm(x) * rng.uniform(0.0, 1.0) ** (1.0 / spec['d'])
        pts.append(x)
    pts.append(np.zeros(spec['d']))
    pts.append(inst.x_star.copy())

    max_g, min_f = 0.0, math.inf
    for x in pts:
        f, g = inst.oracle(x)
        assert f >= -1e-10, f'{spec["id"]}: negative f={f}'
        max_g = max(max_g, float(np.linalg.norm(g)))
        min_f = min(min_f, f)
    assert max_g <= 1.0 + 1e-9, f'{spec["id"]}: Lipschitz violated max ||g||_2={max_g}'

    # Convexity spot-check: the subgradient inequality F(y) >= F(x) + <g(x), y - x> on random chords.
    worst_gap = 0.0
    for _ in range(40):
        x, y = pts[rng.integers(len(pts))], pts[rng.integers(len(pts))]
        fx, gx = inst.oracle(x)
        fy, _ = inst.oracle(y)
        worst_gap = min(worst_gap, float(fy - fx - np.dot(gx, y - x)))
    assert worst_gap >= -1e-9, f'{spec["id"]}: convexity violated by {worst_gap}'

    return {
        **spec,
        'instance_sha256': inst.instance_sha256,
        'f_init': float(inst.f_init),
        'max_checked_grad': round(max_g, 5),
        'min_checked_f': round(min_f, 12),
        'worst_subgrad_gap': round(worst_gap, 12),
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
            'task': 'memory-convex-opt-v3',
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
