"""Instances for weakly-convex-oracle: six families in F(G, rho, Delta), two oracle-budget regimes.

Every instance is the max form of wco_core (a convex coercive floor over k concave-corrected affine
pieces), so weak convexity, the Lipschitz bound and boundedness below hold by construction and are
re-checked here per instance. The families differ in *what makes the budget bind*:

  random_max      overcomplete isotropic directions, with spread-out offsets and curvatures
  narrow_valley   multiple opposing walls with independent tangent directions
  nested_kinks    two layers of cuts meeting near the same point
  shallow_basin   small Delta against large G, the regime where min{rho Delta, G^2} = rho Delta binds
  chain           rotated successive differences; suppressing one wall exposes its successor
  tilted_ridges   clustered but anisotropic slopes with independent smooth curvatures

Usage: generate.py OUT_DIR [--seed N] [--workspace-samples PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wco_core import WeaklyConvexMax, moreau  # noqa: E402

RHO = 1.0
DIMENSIONS = (24, 48)
REGIMES = {'tight': 80, 'moderate': 112}   # oracle calls T
PER_CELL = {'private': 8, 'public': 4, 'samples': 1}
FAMILIES = ('random_max', 'narrow_valley', 'nested_kinks', 'shallow_basin', 'chain', 'tilted_ridges')


def _directions(rng: np.random.Generator, k: int, d: int) -> np.ndarray:
    u = rng.normal(size=(k, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _centres(rng: np.random.Generator, k: int, d: int, lo: float, hi: float) -> np.ndarray:
    """Centres at O(1) radius, drawn as directions times a radius rather than as N(0, I_d).

    N(0, I_d) centres have norm ~ sqrt(d), so the concave pseudo-Huber term grows with the dimension, the
    nonconvex pieces drop below the convex floor, and the origin becomes the global minimum: nothing to
    measure. The per-instance check in verify() catches that, but it is a generator bug, not a class bug.
    """
    return _directions(rng, k, d) * rng.uniform(lo, hi, size=(k, 1))


def _frame(rng: np.random.Generator, d: int) -> np.ndarray:
    """A Haar orthonormal frame (rows), independent for each instance."""
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return (q * np.sign(np.diag(r))).T


def _pieces(a: np.ndarray, b: np.ndarray, v: np.ndarray, s: np.ndarray) -> WeaklyConvexMax:
    gamma = 1.2 * float(np.max(np.linalg.norm(a, axis=1) + s))
    return WeaklyConvexMax(a, b, v, s, RHO, gamma)


def build(family: str, d: int, rng: np.random.Generator) -> WeaklyConvexMax:
    if family == 'random_max':
        k = int(rng.integers(2 * d, 3 * d + 1))
        a = _directions(rng, k, d) * rng.uniform(0.65, 1.10, size=(k, 1))
        s = rng.uniform(0.15, 0.95, size=k)
        v = _centres(rng, k, d, 0.20, 0.85)
        return _pieces(a, rng.uniform(0.30, 0.90, size=k), v, s)

    if family == 'narrow_valley':
        frame = _frame(rng, d)
        normals = max(1, d // 5)
        walls = np.concatenate((frame[:normals], -frame[:normals]))
        walls = np.repeat(walls, 3, axis=0)
        k = len(walls)
        # Nearly opposing normal components create zig-zagging; the independent
        # tangential tilts prevent the valley from reducing to a single pair.
        tangent = _directions(rng, k, d - normals) @ frame[normals:]
        a = 0.80 * walls + 0.19 * tangent + 0.15 * frame[-1]
        s = rng.uniform(0.05, 0.25, size=k)
        v = _centres(rng, k, d, 0.15, 0.50)
        return _pieces(a, rng.uniform(0.63, 0.73, size=k), v, s)

    if family == 'nested_kinks':
        k = 2 * d
        axis = _directions(rng, 1, d)[0]
        centre = rng.uniform(0.35, 0.55) * axis
        # Two slope scales with near-coincident intercepts around a displaced
        # intersection, not merely a large m.
        scales = np.repeat([0.9, 0.45], d)
        a = scales[:, None] * _directions(rng, k, d) - 0.23 * axis
        s = rng.uniform(0.15, 0.65, size=k)
        v = centre + _centres(rng, k, d, 0.05, 0.40)
        gamma = 1.2 * float(np.max(np.linalg.norm(a, axis=1) + s))
        level = gamma * (np.sqrt(1.0 + centre @ centre) - 1.0)
        b = level - a @ centre + s * (np.sqrt(1.0 + np.sum((centre - v)**2, axis=1)) - 1.0)
        b[d:] -= rng.uniform(0.002, 0.020, size=d)
        return WeaklyConvexMax(a, b, v, s, RHO, gamma)

    if family == 'shallow_basin':
        k = 2 * d
        a = _directions(rng, k, d) * rng.uniform(1.20, 2.00, size=(k, 1))
        s = rng.uniform(0.55, 1.0, size=k)
        b = rng.uniform(0.025, 0.085, size=k)      # small Delta relative to G²/rho
        return _pieces(a, b, _centres(rng, k, d, 0.015, 0.10), s)

    if family == 'chain':
        frame = _frame(rng, d)
        a = frame.copy()
        a[:-1] -= rng.uniform(0.5, 0.8, size=(d - 1, 1)) * frame[1:]
        a *= rng.uniform(0.60, 0.85, size=(d, 1))
        offsets = rng.uniform(0.08, 0.19) * np.linspace(0.0, 1.0, d)
        b = rng.uniform(0.65, 0.85) - offsets
        s = rng.uniform(0.12, 0.28, size=d)
        return _pieces(a, b, np.zeros((d, d)), s)

    if family == 'tilted_ridges':
        k = 2 * d
        frame = _frame(rng, d)
        coords = _directions(rng, k, d)
        # A dense axis change hides large differences in sensitivity between
        # directions. Independent centres break common curvature along ridges.
        axis_scales = np.geomspace(1.0, rng.uniform(0.035, 0.075), d)
        a = 1.45 * (coords * axis_scales) @ frame + 0.12 * frame[-1]
        s = rng.uniform(0.18, 0.90, size=k)
        v = _centres(rng, k, d, 0.15, 0.70)
        return _pieces(a, rng.uniform(0.67, 0.90, size=k), v, s)

    raise ValueError(f'unknown family {family}')


def spec(family: str, d: int, regime: str, index: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    f = build(family, d, rng)
    origin = np.zeros(d)
    # m counts the floor: f is the max of m smooth pieces, which is what the class and the target
    # quantity are stated in terms of. rho is the weak convexity constant (only the concave pieces
    # contribute); L is the smoothness of the individual pieces, and the floor is the smoothest one.
    out = {'id': f'{family}/{d}/{regime}/{index}', 'family': family, 'regime': regime,
           'd': d, 'T': REGIMES[regime], 'seed': seed, 'rho': f.rho,
           'gamma': f.gamma, 'm': int(len(f.b)), 'L_component': float(np.abs(f.s).max()),
           'G': f.lipschitz_bound(), 'Delta': f.initial_gap(),
           'grad_norm_at_origin': moreau(f, origin)['grad_norm'],
           'a': f.a[1:].tolist(), 'b': f.b[1:].tolist(), 'v': f.v[1:].tolist(), 's': f.s[1:].tolist()}
    out['instance_sha256'] = hashlib.sha256(
        json.dumps({k: out[k] for k in ('a', 'b', 'v', 's', 'rho', 'gamma')}, sort_keys=True).encode()).hexdigest()
    return out


def verify(sp: dict, rng: np.random.Generator) -> None:
    """Class membership is re-checked per instance: a generator bug must not silently leave the class."""
    f = WeaklyConvexMax(np.asarray(sp['a']), np.asarray(sp['b']), np.asarray(sp['v']), np.asarray(sp['s']),
                        sp['rho'], sp['gamma'])
    d = sp['d']
    if f.lipschitz_bound() > sp['G'] + 1e-9:
        raise AssertionError(f'{sp["id"]}: analytic Lipschitz bound exceeds the declared G')
    if not 0.0 < f.initial_gap() <= sp['Delta'] + 1e-9:
        raise AssertionError(f'{sp["id"]}: nonpositive or unverified initial gap bound')
    for _ in range(200):
        p, q = rng.normal(size=d) * 2.0, rng.normal(size=d) * 2.0
        g = lambda z: f.value(z) + 0.5 * sp['rho'] * float(z @ z)  # noqa: E731
        if g((p + q) / 2) - 0.5 * (g(p) + g(q)) > 1e-9:
            raise AssertionError(f'{sp["id"]}: not rho-weakly convex')
        if abs(f.value(p) - f.value(q)) / float(np.linalg.norm(p - q)) > sp['G'] + 1e-9:
            raise AssertionError(f'{sp["id"]}: Lipschitz constant exceeds the declared G')
    if sp['grad_norm_at_origin'] <= 1e-6:
        raise AssertionError(f'{sp["id"]}: already stationary at the start, nothing to measure')


def write_splits(splits: dict[str, list[dict]], out_dir: Path, workspace_samples: Path | None) -> None:
    for split, instances in splits.items():
        # One instance per line keeps the high-dimensional dense arrays compact.
        # The oracle budget is metadata; it never enters geometry generation.
        payload = '{"instances":[\n' + ',\n'.join(
            json.dumps({**sp, 'T': REGIMES[sp['regime']]}, separators=(',', ':'), allow_nan=False)
            for sp in instances) + '\n]}\n'
        out = out_dir / split
        out.mkdir(parents=True, exist_ok=True)
        (out / 'instances.json').write_text(payload)
        if split == 'samples' and workspace_samples is not None:
            workspace_samples.parent.mkdir(parents=True, exist_ok=True)
            workspace_samples.write_text(payload)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--seed', type=int, default=20261210)
    ap.add_argument('--workspace-samples', type=Path, help='also write the identical served sample file')
    args = ap.parse_args()

    check_rng = np.random.default_rng(args.seed + 7919)
    counter = 0
    splits = {}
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
        splits[split] = instances
        print(f'{split}: verified {len(instances)} instances', flush=True)

    write_splits(splits, args.out_dir, args.workspace_samples)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
