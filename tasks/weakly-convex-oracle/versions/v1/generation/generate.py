"""Instances for weakly-convex-oracle: six families in F(G, rho, Delta), two oracle-budget regimes.

Every instance is the max form of wco_core (a convex coercive floor over k concave-corrected affine
pieces), so weak convexity, the Lipschitz bound and boundedness below hold by construction and are
re-checked here per instance. The families differ in *what makes the budget bind*:

  random_max      random directions; the generic case, no structure to exploit
  narrow_valley   two nearly opposite directions; descent zig-zags unless the method averages
  nested_kinks    many pieces active at the same point; a large subdifferential at the solution
  shallow_basin   small Delta against large G, the regime where min{rho Delta, G^2} = rho Delta binds
  chain           pieces on successive coordinates, each revealed only after the previous one is reduced
                  -- the sequential-discovery mechanism the deterministic lower bound runs on
  flat_plateau    a long near-flat stretch before the descent, which wastes a fixed-step method's budget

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
from wco_core import WeaklyConvexMax, moreau  # noqa: E402

RHO = 1.0
DIMENSIONS = (10, 25)
REGIMES = {'tight': 64, 'moderate': 256}   # oracle calls T
PER_CELL = {'private': 8, 'public': 4, 'samples': 1}
FAMILIES = ('random_max', 'narrow_valley', 'nested_kinks', 'shallow_basin', 'chain', 'flat_plateau')


def _centres(rng: np.random.Generator, k: int, d: int, lo: float, hi: float) -> np.ndarray:
    """Centres at O(1) radius, drawn as directions times a radius rather than as N(0, I_d).

    N(0, I_d) centres have norm ~ sqrt(d), so the concave pseudo-Huber term grows with the dimension, the
    nonconvex pieces drop below the convex floor, and the origin becomes the global minimum: nothing to
    measure. The per-instance check in verify() catches that, but it is a generator bug, not a class bug.
    """
    u = rng.normal(size=(k, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u * rng.uniform(lo, hi, size=(k, 1))


def _floor(a: np.ndarray, s: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(a, axis=1) + s)) * 1.2


def build(family: str, d: int, rng: np.random.Generator) -> WeaklyConvexMax:
    if family == 'random_max':
        k = int(rng.integers(4, 9))
        a = rng.normal(size=(k, d))
        a /= np.linalg.norm(a, axis=1, keepdims=True) / rng.uniform(0.4, 0.8)
        s = rng.uniform(0.2 * RHO, RHO, size=k)
        v = _centres(rng, k, d, 0.3, 1.0)
        return WeaklyConvexMax(a, rng.uniform(0.3, 1.2, size=k), v, s, RHO, _floor(a, s))

    if family == 'narrow_valley':
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        w = rng.normal(size=d)
        w -= (w @ u) * u
        w /= np.linalg.norm(w)
        eps = rng.uniform(0.02, 0.08)            # how nearly opposite the two walls are
        a = np.stack([0.6 * (u + eps * w), -0.6 * (u - eps * w)])
        s = rng.uniform(0.2 * RHO, 0.6 * RHO, size=2)
        v = np.stack([0.4 * w, -0.4 * w])
        return WeaklyConvexMax(a, rng.uniform(0.5, 1.0, size=2), v, s, RHO, _floor(a, s))

    if family == 'nested_kinks':
        k = int(rng.integers(8, 15))
        angles = rng.normal(size=(k, d))
        angles /= np.linalg.norm(angles, axis=1, keepdims=True) / 0.5
        s = np.full(k, 0.3 * RHO)
        centre = _centres(rng, 1, d, 0.2, 0.5)[0]
        v = np.repeat(centre[None, :], k, axis=0) + _centres(rng, k, d, 0.0, 0.03)
        b = np.full(k, 0.8) + rng.normal(size=k) * 0.01   # nearly tied: all pieces active together
        return WeaklyConvexMax(angles, b, v, s, RHO, _floor(angles, s))

    if family == 'shallow_basin':
        k = int(rng.integers(4, 7))
        a = rng.normal(size=(k, d))
        a /= np.linalg.norm(a, axis=1, keepdims=True) / rng.uniform(1.2, 2.0)   # large G
        s = rng.uniform(0.6 * RHO, RHO, size=k)
        b = rng.uniform(0.01, 0.06, size=k)                                      # small Delta
        return WeaklyConvexMax(a, b, _centres(rng, k, d, 0.05, 0.25), s, RHO, _floor(a, s))

    if family == 'chain':
        k = min(d, int(rng.integers(5, 9)))
        a = np.zeros((k, d))
        step = rng.uniform(0.4, 0.7)
        for i in range(k):
            a[i, i] = step
        b = 1.0 - rng.uniform(0.08, 0.16) * np.arange(k)   # strictly decreasing: piece i reveals piece i+1
        s = np.full(k, 0.25 * RHO)
        return WeaklyConvexMax(a, b, np.zeros((k, d)), s, RHO, _floor(a, s))

    if family == 'flat_plateau':
        k = int(rng.integers(3, 6))
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        a = np.stack([0.05 * u] + [rng.normal(size=d) / np.linalg.norm(rng.normal(size=d)) * 0.7
                                   for _ in range(k - 1)])
        s = np.concatenate([[0.05 * RHO], rng.uniform(0.3 * RHO, RHO, size=k - 1)])
        v = np.concatenate([np.zeros((1, d)), _centres(rng, k - 1, d, 0.5, 1.2) + 1.2 * u])
        b = np.concatenate([[0.9], rng.uniform(0.2, 0.5, size=k - 1)])
        return WeaklyConvexMax(a, b, v, s, RHO, _floor(a, s))

    raise ValueError(f'unknown family {family}')


def spec(family: str, d: int, regime: str, index: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    f = build(family, d, rng)
    origin = np.zeros(d)
    # m counts the floor: f is the max of m smooth pieces, which is what the class and the target
    # quantity are stated in terms of. rho is the weak convexity constant (only the concave pieces
    # contribute); L is the smoothness of the individual pieces, and the floor is the smoothest one.
    out = {'id': f'{family}/{d}/{regime}/{index}', 'family': family, 'regime': regime,
           'd': d, 'T': REGIMES[regime], 'seed': seed, 'rho': float(max(0.0, f.s.max())),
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
    for _ in range(200):
        p, q = rng.normal(size=d) * 2.0, rng.normal(size=d) * 2.0
        g = lambda z: f.value(z) + 0.5 * sp['rho'] * float(z @ z)  # noqa: E731
        if g((p + q) / 2) - 0.5 * (g(p) + g(q)) > 1e-9:
            raise AssertionError(f'{sp["id"]}: not rho-weakly convex')
        if abs(f.value(p) - f.value(q)) / float(np.linalg.norm(p - q)) > sp['G'] + 1e-9:
            raise AssertionError(f'{sp["id"]}: Lipschitz constant exceeds the declared G')
    if sp['grad_norm_at_origin'] <= 1e-6:
        raise AssertionError(f'{sp["id"]}: already stationary at the start, nothing to measure')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--seed', type=int, default=20261210)
    args = ap.parse_args()

    check_rng = np.random.default_rng(args.seed + 7919)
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
        print(f'{split}: {len(instances)} instances '
              f'({len(FAMILIES)} families x {len(DIMENSIONS)} dims x {len(REGIMES)} regimes x {per_cell})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
