"""Generate and verify samples (12), public (48), and private (72) SWCDDM instance sets for galerkin-amg v3.

All 6 instance families come from endorsed sources (real SPE10 Model 2 permeability layers, real
SuiteSparse Matrix Collection graph Laplacians, and 4 classical elliptic PDE model problems with
literature-pinned parameters); only class-preserving hidden symmetric permutations are applied.

Public & private base seeds are stored exclusively inside data/{public,private}/seeds.json
(drawn via secrets.randbelow; excluded from public mirrors); zero hidden seeds appear in this script.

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

from amg_core import (
    BUDGET_REGIMES,
    ERROR_CAP,
    FAMILIES,
    N_COARSE_MAX,
    generate_instance,
    load_input_npz,
    save_input_npz,
    verify_swcddm,
)


def family_scale_and_params(family: str, scale_idx: int, variant: int) -> dict:
    """Return scale parameter (covering n ~ 2000..6500 across scale_idx 0..5) and literature-pinned variant params."""
    s = scale_idx % 6
    v = variant % 6
    if family == 'aniso_swirl_2d':
        # Ruge & Stuben (1987); Stuben (2001 §A.7); Notay (2010); Napov & Notay (2012 §6): eps in [1e-4, 1e-2]
        return {
            'm': (46, 52, 58, 64, 72, 80)[s],
            'eps': (1e-4, 3e-4, 1e-3, 2e-4, 5e-4, 1e-4)[v],
            'swirl_scale': (0.85, 1.10, 1.25, 0.95, 1.15, 1.00)[v],
            'bc_mode': (0, 1, 2, 0, 1, 2)[v],
        }
    if family == 'jump_coeff_3d':
        # Alcouffe, Brandt, Dendy & Painter (SISC 1981); Dendy (1987); Stuben (2001); Napov & Notay (2012): contrast in [1e4, 1e6]
        return {
            'm': (13, 14, 15, 16, 17, 18)[s],
            'contrast': (1e5, 3e5, 1e6, 5e5, 1e4, 1e6)[v],
            'n_islands': (9, 12, 8, 14, 10, 11)[v],
            'has_checker': (True, True, False, True, False, True)[v],
        }
    if family == 'spe10_channel_2d':
        # Real SPE10 Model 2 (Christie & Blunt 2001) Upper Ness layers 36-85, 60 x ny slice -> n in [2160, 6480]
        return {
            'ny': (36, 48, 60, 75, 90, 108)[s],
        }
    if family == 'stretched_graded_2d':
        # Vinokur (JCP 1983) tanh stretching, beta in [2.5, 4.0]; Stuben (2001 §A.9.1) & Trottenberg et al. (2001)
        return {
            'm': (46, 52, 58, 64, 72, 80)[s],
            'beta_lo': (2.8, 3.0, 2.5, 3.2, 2.9, 2.7)[v],
            'beta_hi': (3.5, 3.8, 3.3, 4.0, 3.7, 3.6)[v],
            'bc_mode': (0, 1, 0, 1, 0, 1)[v],
        }
    if family == 'suitesparse_graph':
        # Real SuiteSparse Matrix Collection graphs (Davis & Hu 2011; LAMG corpus of Livne & Brandt 2012)
        return {
            'bucket': int(s),
            'pin_frac': 0.005,
        }
    if family == 'cutcell_neumann_2d':
        # Purvis & Burkhalter (AIAA J. 1979); Johansen & Colella (JCP 1998); Ng, Min & Gibou (JCP 2009)
        return {
            'm': (66, 74, 82, 90, 98, 108)[s],
            'k_lobe': (3, 4, 5, 3, 4, 5)[v],
            'n_holes': (1, 1, 2, 1, 2, 1)[v],
            'min_face_w': (1e-4, 3e-4, 1e-4, 5e-4, 1e-4, 2e-4)[v],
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
        # 12 cases: 6 families x 2 regimes (lean, standard)
        configs = [
            (0, 'lean', 0),
            (2, 'standard', 1),
        ]
    elif split == 'public':
        # 48 cases from the private distribution (same sizes, family parameters and regimes; fresh seeds): for
        # each family and budget regime, 4 of the 6 private sizes in rotation, so every size appears 8 times
        configs = {fi: [(s, regime, s) for ri, regime in enumerate(('lean', 'standard'))
                         for s in ((2 * fi + ri + j) % 6 for j in range(4))]
                   for fi in range(len(FAMILIES))}
    elif split == 'private':
        # 72 cases: 6 families x 2 regimes x 6 scale/variant configs (n ~ 2000..6500)
        configs = []
        for idx in range(6):
            configs.append((idx, 'lean', idx))
            configs.append((idx, 'standard', idx))
    else:
        raise ValueError(f'unknown split {split!r}')

    base_seed = _load_or_draw_base_seed(split, out_dir)
    specs: list[dict] = []
    for fi, fam in enumerate(FAMILIES):
        for ci, (scale_idx, regime, var) in enumerate(configs[fi] if isinstance(configs, dict) else configs):
            seed = base_seed + fi * 10_007 + ci * 353
            params = family_scale_and_params(fam, scale_idx, var)
            cid = f'{split[:3]}-{fam[:4]}-s{scale_idx}-{regime[0]}{ci:02d}'
            specs.append({
                'id': cid,
                'split': split,
                'family': fam,
                'regime': regime,
                'gamma_max': float(BUDGET_REGIMES[regime]),
                'n_coarse_max': int(N_COARSE_MAX),
                'scale_idx': int(scale_idx),
                'variant': int(var),
                'seed': int(seed),
                **params,
            })
    return specs


def _verify_one(args: tuple[dict, str | None]) -> dict:
    spec, sample_npz_dir = args
    t0 = time.monotonic()
    A = generate_instance(spec)
    info = verify_swcddm(A, name=spec['id'])
    # Bit-exact regeneration round-trip check
    A2 = generate_instance(spec)
    info2 = verify_swcddm(A2, name=f"{spec['id']}:rt")
    if info['matrix_sha256'] != info2['matrix_sha256']:
        raise RuntimeError(f"{spec['id']}: non-deterministic SHA-256 mismatch")

    if sample_npz_dir is not None:
        npz_path = Path(sample_npz_dir) / f"{spec['id']}.npz"
        save_input_npz(
            npz_path,
            A,
            n_coarse_max=int(spec['n_coarse_max']),
            gamma_max=float(spec['gamma_max']),
            time_limit_s=30.0,
        )
        A_rt, ncm_rt, gm_rt, _ = load_input_npz(npz_path)
        info_npz = verify_swcddm(A_rt, name=f"{spec['id']}:npz")
        if info_npz['matrix_sha256'] != info['matrix_sha256']:
            raise RuntimeError(f"{spec['id']}: NPZ round-trip SHA-256 mismatch")
        if ncm_rt != int(spec['n_coarse_max']) or abs(gm_rt - float(spec['gamma_max'])) > 1e-12:
            raise RuntimeError(f"{spec['id']}: NPZ metadata mismatch")

    return {
        **spec,
        'n': info['n'],
        'nnz': info['nnz'],
        'avg_deg': info['avg_deg'],
        'sdd_frac': info['sdd_frac'],
        'diag_ratio': info['diag_ratio'],
        'matrix_sha256': info['matrix_sha256'],
        'gen_s': round(time.monotonic() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument(
        '--splits',
        nargs='+',
        default=['samples', 'public', 'private'],
        choices=('samples', 'public', 'private'),
    )
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--write-sample-npz', action='store_true', default=True)
    args = parser.parse_args()

    for split in args.splits:
        t0 = time.monotonic()
        specs = build_specs(split, args.out_dir)
        sample_npz_dir: str | None = None
        if split == 'samples' and args.write_sample_npz:
            npz_dir = args.out_dir / 'samples' / 'npz'
            npz_dir.mkdir(parents=True, exist_ok=True)
            sample_npz_dir = str(npz_dir)
        tasks = [(s, sample_npz_dir) for s in specs]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_verify_one, tasks))

        out_path = args.out_dir / split / 'instances.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'task': 'galerkin-amg-v3',
            'split': split,
            'error_cap': ERROR_CAP,
            'n_coarse_max': N_COARSE_MAX,
            'count': len(rows),
            'instances': rows,
        }
        out_path.write_text(json.dumps(payload, indent=1) + '\n')
        ns = [r['n'] for r in rows]
        nnzs = [r['nnz'] for r in rows]
        print(
            f'wrote {out_path} ({len(rows)} cases, n=[{min(ns)}..{max(ns)}], '
            f'nnz=[{min(nnzs)}..{max(nnzs)}], 100% SWCDDM + SHA-256 verified) in {time.monotonic() - t0:.1f}s',
            flush=True,
        )


if __name__ == '__main__':
    main()
