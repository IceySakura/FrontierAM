"""Generate and certify samples (12), public (48), and private (72) splits for sfm-query-complexity v4.

Public & private base seeds are stored exclusively inside data/{public,private}/seeds.json
(excluded from public GitHub mirrors by scripts/ops/sync_github.sh); ZERO hidden seeds appear in this script.

Every instance is offline-certified with:
  - exact global optimum f* (max-flow primal-dual certificate for GENRMF cuts; Edmonds base-polyhedron
    dual_gap <= 1e-6 * |f*| via QR-stabilized Fujishige-Wolfe MNP otherwise)
  - f(empty) == 0, f(V) == 0, elim_count == 0 (100% of singletons and co-singletons non-eliminable)
  - strictly interior global minimizer |S*|/n in [0.15, 0.85]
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

from sfm_core import ERROR_CAP, FAMILIES, TAU, SFMOracle, budget_for, certify_instance

FAM_TAG = {
    'genrmf_long': 'rmfl',
    'genrmf_wide': 'rmfw',
    'concave_over_modular': 'conc',
    'clustered_concave': 'clus',
    'logdet_dpp': 'logd',
    'cgjs_layered': 'cgjs',
}

# 6 sizes per family inside n in [160, 384]:
# - genrmf_long: exact a = round(2^(x/4)), b = round(2^(x/2)), n = a^2 b
GENRMF_LONG_SIZES = ((4, 13), (4, 14), (4, 15), (4, 16), (4, 18), (4, 20))
# - genrmf_wide: a ~ 2^(2x/5), b ~ 2^(x/5), n = a^2 b (incl. Fujishige-Isotani Table 4: (9,4)=324)
GENRMF_WIDE_SIZES = ((8, 3), (9, 3), (8, 4), (10, 3), (9, 4), (11, 3))
# - general families: exact v3 size ladder
GENERAL_SIZES = (160, 200, 240, 288, 320, 384)


def family_size_and_params(family: str, variant: int, sample_override: int | None = None) -> tuple[int, dict]:
    v = variant % 6
    if family == 'genrmf_long':
        a_f, b_f = GENRMF_LONG_SIZES[v] if sample_override is None else ((4, 13) if sample_override == 0 else (4, 15))
        return a_f * a_f * b_f, {
            'a_frame': a_f,
            'b_frames': b_f,
            'c1': 1,
            'c2': 100,
            'frust_frac': (0.14, 0.16, 0.18, 0.15, 0.17, 0.19)[v],
        }
    if family == 'genrmf_wide':
        a_f, b_f = GENRMF_WIDE_SIZES[v] if sample_override is None else ((8, 3) if sample_override == 0 else (9, 3))
        return a_f * a_f * b_f, {
            'a_frame': a_f,
            'b_frames': b_f,
            'c1': 1,
            'c2': 100,
            'frust_frac': (0.18, 0.20, 0.22, 0.19, 0.21, 0.23)[v],
        }
    n_val = GENERAL_SIZES[v] if sample_override is None else (192 if sample_override == 0 else 240)
    if family == 'concave_over_modular':
        phi_kind = ('sqrt', 'log', 'sqrt', 'log', 'sqrt', 'log')[v]
        return n_val, {
            'phi_kind': phi_kind,
            'sigma_w1': (1.08, 1.18, 1.12, 1.24, 1.16, 1.28)[v],
            'r_spread': (0.38, 0.40, 0.42, 0.46, 0.40, 0.48)[v],
        }
    if family == 'clustered_concave':
        return n_val, {
            'n_clusters': (12, 14, 16, 18, 20, 16)[v],
            'scale_span': (8.0, 10.0, 12.0, 9.0, 14.0, 11.0)[v],
        }
    if family == 'logdet_dpp':
        return n_val, {
            'n_clusters': (12, 14, 16, 14, 16, 16)[v],
            'r_tot': (36, 40, 40, 44, 44, 48)[v],
            'scale_span': (2.2, 2.5, 2.8, 2.4, 3.0, 2.6)[v],
            'c0': 1.0,
            'frust_frac': (0.15, 0.16, 0.18, 0.17, 0.19, 0.16)[v],
            'rad_tight': (0.28, 0.26, 0.25, 0.27, 0.26, 0.28)[v],
            'rad_wide': (1.12, 1.10, 1.05, 1.10, 1.08, 1.12)[v],
        }
    if family == 'cgjs_layered':
        # Carried over unchanged from sfm-query-complexity v3
        return n_val, {
            'n_layers': (10, 12, 14, 12, 10, 14)[v],
            'scale_span': (18.0, 22.0, 26.0, 20.0, 24.0, 16.0)[v],
            'gate_mult': (1.0, 1.2, 0.9, 1.15, 0.85, 1.25)[v],
            'frust_frac': (0.28, 0.30, 0.32, 0.26, 0.31, 0.29)[v],
        }
    raise ValueError(f'unknown family {family!r}')


def _load_or_draw_base_seed(split: str, out_dir: Path) -> int:
    if split == 'samples':
        return 44_000
    seed_file = out_dir / split / 'seeds.json'
    if seed_file.exists():
        return int(json.loads(seed_file.read_text())['base_seed'])
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    base_seed = int(secrets.randbelow(1_500_000_000) + 100_000_000)
    seed_file.write_text(json.dumps({'split': split, 'base_seed': base_seed}, indent=1) + '\n')
    return base_seed


def build_specs(split: str, out_dir: Path) -> list[dict]:
    base_seed = _load_or_draw_base_seed(split, out_dir)
    specs = []
    for fi, fam in enumerate(FAMILIES):
        if split == 'samples':
            # 12 cases: 6 families x 2 regimes
            entries = [('tight', 0, 0), ('moderate', 1, 1)]
        elif split == 'public':
            # 48 cases from the private distribution (same sizes, family params and regimes; fresh seeds)
            entries = [(regime, s, None) for ri, regime in enumerate(('tight', 'moderate'))
                       for s in ((2 * fi + ri + j) % 6 for j in range(4))]
        elif split == 'private':
            # 72 cases: 6 families x 2 regimes x 6 sizes
            entries = []
            for idx in range(6):
                entries.append(('tight', idx, None))
                entries.append(('moderate', idx, None))
        else:
            raise ValueError(f'unknown split {split!r}')

        for ci, (regime, var, sample_ov) in enumerate(entries):
            n_val, params = family_size_and_params(fam, var, sample_override=sample_ov)
            Q = budget_for(n_val, regime)
            seed = base_seed + fi * 10_009 + ci * 359
            cid = f'{split[:3]}-{FAM_TAG[fam]}-n{n_val}-{regime[0]}{ci:02d}'
            specs.append({
                'id': cid,
                'split': split,
                'family': fam,
                'regime': regime,
                'n': n_val,
                'budget': Q,
                'seed': seed,
                **params,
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
            'task': 'sfm-query-complexity-v4',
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
