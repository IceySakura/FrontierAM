"""Generate and verify samples (12), public (48), and private (72) instance sets for hss-approximation v1.

For every instance, computes:
  - exact mathematically guaranteed lower bound lb_frob2 <= E_{L,k}(A)
  - exact HODLR lower bound hodlr_frob2 (diagnostic)
  - explicit greedy Alg 1 error (Amsel et al. SIMAX 2026 Theorem 6) as an offline ceiling sanity check
  - SHA-256 digest of the generated N x N float64 matrix (verified by grader to guarantee bit-exact reproducibility)

Private/public seed namespaces are kept strictly separate from samples; data/public and data/private are excluded
from the public GitHub mirror by scripts/ops/sync_github.sh.

Usage: python3 generate.py [--out-dir DATA_DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hss_core import (
    ERROR_CAP,
    exact_hss_lower_bound,
    expand_hss,
    explicit_greedy_hss,
    log10_excess,
    make_matrix,
)

FAMILIES = (
    'banded_inv',
    'schur_grid',
    'bie_kernel',
    'matern_kernel',
    'noisy_hss',
    'adversarial_coupled',
)


def budget_for(L: int, k: int, regime: str) -> int:
    N = (1 << (L + 1)) * k
    if regime == 'tight':
        q = 12 * k if k <= 4 else 10 * k
    elif regime == 'moderate':
        q = min(5 * k * L, N // 4)
    else:
        raise ValueError(regime)
    assert q <= N // 4 and q >= 4 * k + 4, f'invalid budget {q} for L={L}, k={k}, N={N}'
    return int(q)


def family_params(family: str, k: int, variant: int) -> dict:
    """Diverse physical/structural parameters per family so no single fixed kernel/bandwidth repeats."""
    if family == 'banded_inv':
        bws = (2 * k + 2, 2 * k + 4, 3 * k, 2 * k + 3, 3 * k + 2, 2 * k + 5)
        nonsyms = (0.0, 0.25, 0.45, 0.15, 0.35, 0.55)
        margins = (0.10, 0.15, 0.08, 0.12, 0.20, 0.09)
        perturbs = (0.06, 0.08, 0.10, 0.07, 0.09, 0.11)
        v = variant % len(bws)
        return {'bandwidth': bws[v], 'nonsym': nonsyms[v], 'diag_margin': margins[v], 'perturb': perturbs[v]}
    if family == 'schur_grid':
        widths = (10, 10, 10, 10, 10, 10)
        hets = (0.8, 1.2, 1.5, 1.0, 1.4, 0.6)
        v = variant % len(hets)
        return {'grid_width': widths[v], 'heterogeneity': hets[v]}
    if family == 'bie_kernel':
        modes = (4, 5, 6, 5, 7, 4)
        kappas = (10.0, 14.0, 18.0, 12.0, 20.0, 16.0)
        oscs = (0.35, 0.45, 0.55, 0.40, 0.60, 0.50)
        v = variant % len(kappas)
        return {'n_modes': modes[v], 'wavenumber': kappas[v], 'osc_weight': oscs[v]}
    if family == 'matern_kernel':
        # Always 2D clustered points (1D Matérn-1/2 and 3/2 are exact rank-1/2 semiseparable!)
        nus = ('1/2', '3/2', 'rq', '1/2', '3/2', 'rq')
        ells = (0.18, 0.14, 0.20, 0.12, 0.16, 0.11)
        alphas = (0.75, 0.75, 0.65, 0.75, 0.75, 0.90)
        v = variant % len(nus)
        return {'point_dim': 2, 'nu': nus[v], 'lengthscale': ells[v], 'alpha': alphas[v]}
    if family == 'noisy_hss':
        ratios = (0.12, 0.18, 0.25, 0.15, 0.22, 0.30)
        v = variant % len(ratios)
        return {'noise_ratio': ratios[v]}
    if family == 'adversarial_coupled':
        deltas = (0.12, 0.16, 0.10, 0.18, 0.14, 0.20)
        noises = (0.03, 0.05, 0.02, 0.06, 0.04, 0.05)
        tws = (0.25, 0.28, 0.22, 0.30, 0.25, 0.27)
        v = variant % len(deltas)
        return {'delta': deltas[v], 'noise_ratio': noises[v], 'trap_weight': tws[v]}
    raise ValueError(family)


def _load_or_draw_base_seed(split: str, out_dir: Path) -> int:
    if split == 'samples':
        return 20_000
    # Public & private seeds live strictly inside data/{public,private}/seeds.json (excluded from GitHub mirror).
    seed_file = out_dir / split / 'seeds.json'
    if seed_file.exists():
        return int(json.loads(seed_file.read_text())['base_seed'])
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    base_seed = int(secrets.randbelow(1_500_000_000) + 100_000_000)
    seed_file.write_text(json.dumps({'split': split, 'base_seed': base_seed}, indent=1) + '\n')
    return base_seed


def build_specs(split: str, out_dir: Path) -> list[dict]:
    if split == 'samples':
        # 12 cases: 6 families x 2 regimes (L=6, k=4 tight; L=6, k=8 moderate)
        configs = [(6, 4, 'tight', 0), (6, 8, 'moderate', 1)]
    elif split == 'public':
        # 48 cases from the private distribution (same sizes, family parameters and regimes; fresh seeds): for
        # each family and budget regime, 4 of the 6 private sizes in rotation, so every size appears 8 times
        lk_list = [(6, 4), (6, 6), (6, 8), (7, 4), (7, 8), (8, 4)]
        configs = {fi: [(*lk_list[s], regime, s) for ri, regime in enumerate(('tight', 'moderate'))
                         for s in ((2 * fi + ri + j) % 6 for j in range(4))]
                   for fi in range(len(FAMILIES))}
    elif split == 'private':
        # 72 cases: 6 families x 2 regimes x 6 (L, k) configs (N in {512, 768, 1024, 2048}, L in {6, 7, 8}, k in {4, 6, 8})
        lk_list = [(6, 4), (6, 6), (6, 8), (7, 4), (7, 8), (8, 4)]
        configs = []
        for idx, (L, k) in enumerate(lk_list):
            configs.append((L, k, 'tight', idx))
            configs.append((L, k, 'moderate', idx))
    else:
        raise ValueError(split)
    base_seed = _load_or_draw_base_seed(split, out_dir)

    specs = []
    for fi, fam in enumerate(FAMILIES):
        for ci, (L, k, regime, var) in enumerate(configs[fi] if isinstance(configs, dict) else configs):
            N = (1 << (L + 1)) * k
            Q = budget_for(L, k, regime)
            seed = base_seed + fi * 10_003 + ci * 317
            cid = f'{split[:3]}-{fam[:4]}-L{L}k{k}-{regime[0]}{ci:02d}'
            spec = {
                'id': cid,
                'split': split,
                'family': fam,
                'regime': regime,
                'L': L,
                'k': k,
                'N': N,
                'budget': Q,
                'seed': seed,
                **family_params(fam, k, var),
            }
            specs.append(spec)
    return specs


def _compute_one(spec: dict) -> dict:
    t0 = time.monotonic()
    A = make_matrix(spec)
    mat_sha = hashlib.sha256(np.ascontiguousarray(A, dtype='<f8').tobytes()).hexdigest()
    lb = exact_hss_lower_bound(A, spec['L'], spec['k'])
    fg = explicit_greedy_hss(A, spec['L'], spec['k'])
    eg = float(np.sum((A - expand_hss(fg)) ** 2))
    frob2 = float(np.sum(A ** 2))
    assert lb['lb_frob2'] > 0.0 and lb['lb_frob2'] / frob2 >= 1e-12, (
        f'{spec["id"]}: degenerate lower bound {lb["lb_frob2"]:.3e} (frob2={frob2:.3e})'
    )
    assert lb['lb_frob2'] <= eg * (1.0 + 1e-10), f'{spec["id"]}: LB > greedy!'
    return {
        **spec,
        'matrix_sha256': mat_sha,
        'frob2': frob2,
        'lb_frob2': lb['lb_frob2'],
        'hodlr_frob2': lb['hodlr_frob2'],
        'explicit_greedy_frob2': eg,
        'explicit_greedy_log10_excess': log10_excess(eg, lb['lb_frob2']),
        'gen_and_lb_s': round(time.monotonic() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--splits', nargs='+', default=['samples', 'public', 'private'],
                        choices=('samples', 'public', 'private'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    for split in args.splits:
        t0 = time.monotonic()
        specs = build_specs(split, args.out_dir)
        print(f'Generating {split}: {len(specs)} instances with {args.workers} workers...', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_compute_one, specs))
        out_path = args.out_dir / split / 'instances.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'task': 'hss-approximation-v2',
            'split': split,
            'error_cap': ERROR_CAP,
            'count': len(rows),
            'instances': rows,
        }
        out_path.write_text(json.dumps(payload, indent=1) + '\n')
        mean_g = float(np.mean([r['explicit_greedy_log10_excess'] for r in rows]))
        min_lb = min(r['lb_frob2'] for r in rows)
        print(f'  wrote {out_path} ({len(rows)} cases, min LB={min_lb:.2e}, '
              f'mean explicit_greedy log10={mean_g:.3f}) in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
