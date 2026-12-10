"""Instances for coordinate-oracle: six families of (H_0, H_1)-smooth convex functions, two budget regimes.

Every instance is a cosh-ridge sum (cdo_core), so convexity and the (H_0, H_1) inequality hold by
construction and are re-checked here per instance. The families vary the two things that matter for this
question:

  how deep the start sits in the high-curvature region  -- the H_1 term only acts if it is deep
  how anisotropic the coordinates are                   -- uniform sampling pays d, non-uniform pays S_1/2

  mild            b scale 3, isotropic rows        the gentle end of the regime that still has an H_1 phase
  deep            b scale 5, isotropic rows        a long large-gradient phase to escape before acceleration
  spiky           b scale 4, a few rows much longer than the rest; max_j ||a_j||^2 >> mean
  axis_skew       b scale 4, column norms spread over two decades; this is where S_1/2 beats d
  coupled         b scale 5, rows drawn from a low-rank subspace plus noise; coordinates are correlated
  heavy_tail      b scale 4, row norms from a heavy-tailed law; a few directions dominate H_1

Usage: generate.py OUT_DIR [--seed N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdo_core import CoshRidgeSum  # noqa: E402

DIMENSIONS = (20, 50)
REGIMES = {'tight': 2000, 'moderate': 8000}     # coordinate-derivative calls T
PER_CELL = {'private': 8, 'public': 4, 'samples': 1}
FAMILIES = ('mild', 'deep', 'spiky', 'axis_skew', 'coupled', 'heavy_tail')
MU = 0.02


def build(family: str, d: int, rng: np.random.Generator) -> CoshRidgeSum:
    m = 2 * d
    rows = rng.normal(size=(m, d)) / np.sqrt(d)

    if family == 'mild':
        a, b_scale = rows * 0.6, 3.0
    elif family == 'deep':
        a, b_scale = rows * 0.6, 5.0
    elif family == 'spiky':
        a = rows * 0.6
        a[rng.choice(m, size=max(1, m // 10), replace=False)] *= 3.0
        b_scale = 4.0
    elif family == 'axis_skew':
        a = rows * 0.6 * np.logspace(-1.0, 1.0, d)[None, :]
        b_scale = 4.0
    elif family == 'coupled':
        basis = rng.normal(size=(max(2, d // 5), d))
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        a = (rng.normal(size=(m, basis.shape[0])) @ basis + 0.2 * rows) * 0.6
        # Correlated rows concentrate a.x, so this family needs a deeper start than the others to reach
        # the same curvature ratio: at b = 4 it dips below the 2x floor that verify() enforces.
        b_scale = 5.0
    elif family == 'heavy_tail':
        a = rows * 0.6 * rng.pareto(2.0, size=(m, 1)) ** 0.5
        b_scale = 4.0
    else:
        raise ValueError(f'unknown family {family}')

    # cosh overflows past ~700; cap the row scale so the deepest start stays representable.
    worst = float(np.max(np.abs(a) @ np.ones(d)) + b_scale * 3.0)
    if worst > 200.0:
        a = a * (200.0 / worst)
    return CoshRidgeSum(a, rng.normal(size=m) * b_scale, MU)


def spec(family: str, d: int, regime: str, index: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    f = build(family, d, rng)
    xstar, fstar = f.minimum()
    h0, h1 = f.smoothness_constants()
    origin = np.zeros(d)
    out = {'id': f'{family}/{d}/{regime}/{index}', 'family': family, 'regime': regime,
           'd': d, 'T': REGIMES[regime], 'seed': seed, 'mu': f.mu,
           'H0': h0, 'H1': h1, 'f_star': fstar, 'gap_at_origin': f.value(origin) - fstar,
           'R': float(np.linalg.norm(xstar)),
           'a': f.a.tolist(), 'b': f.b.tolist()}
    out['instance_sha256'] = hashlib.sha256(
        json.dumps({k: out[k] for k in ('a', 'b', 'mu')}, sort_keys=True).encode()).hexdigest()
    return out


def verify(sp: dict, rng: np.random.Generator) -> None:
    """Class membership is re-checked per instance: a generator bug must not silently leave the class."""
    f = CoshRidgeSum(np.asarray(sp['a']), np.asarray(sp['b']), sp['mu'])
    d, fstar = sp['d'], sp['f_star']
    for _ in range(40):
        x = rng.normal(size=d) * rng.uniform(0.2, 1.5)
        hess = f.hessian(x)
        if float(np.linalg.eigvalsh(hess)[0]) < -1e-9:
            raise AssertionError(f'{sp["id"]}: not convex')
        if float(np.linalg.eigvalsh(hess)[-1]) > sp['H0'] + sp['H1'] * (f.value(x) - fstar) + 1e-6:
            raise AssertionError(f'{sp["id"]}: violates the declared (H_0, H_1) bound')
    if sp['gap_at_origin'] < 1e-3:
        raise AssertionError(f'{sp["id"]}: already optimal at the start, nothing to measure')
    # the H_1 term must actually act, or the instance is plain L-smooth wearing the class's clothes
    ratio = float(np.linalg.eigvalsh(f.hessian(np.zeros(d)))[-1] /
                  max(np.linalg.eigvalsh(f.hessian(f.minimum()[0]))[-1], 1e-12))
    if ratio < 2.0:
        raise AssertionError(f'{sp["id"]}: curvature at the start is only {ratio:.2f}x that at the optimum; '
                             f'the H_1 term never acts and the instance is effectively L-smooth')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--seed', type=int, default=20261210)
    args = ap.parse_args()

    check_rng = np.random.default_rng(args.seed + 104729)
    counter = 0
    for split, per_cell in PER_CELL.items():
        instances = []
        for family in FAMILIES:
            for d in DIMENSIONS:
                for regime in REGIMES:
                    for index in range(per_cell):
                        counter += 1
                        sp = spec(family, d, regime, index, args.seed * 1000 + counter)
                        verify(sp, check_rng)
                        instances.append(sp)
        out = args.out_dir / split
        out.mkdir(parents=True, exist_ok=True)
        (out / 'instances.json').write_text(json.dumps({'instances': instances}, indent=1) + '\n')
        gaps = [s['gap_at_origin'] for s in instances]
        print(f'{split}: {len(instances)} instances, gap at origin {min(gaps):.3g} to {max(gaps):.3g}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
