"""Checks the instance class really is the class the task claims, and that the scored quantity is computable.

Four things have to hold before this can be a task at all:

  1. every instance is rho-weakly convex,
  2. every instance is G-Lipschitz for the G the generator declares,
  3. the Moreau measurement ||grad f_{1/(2 rho)}(x)|| = 2 rho ||x - prox(x)|| agrees with an independent
     solver -- without this the program half is scoring noise,
  4. the measurement actually comes down under a plain method, so there is something to be better at.

Check 4 is the one that caught the first version of the class: with no convex floor the concave pieces
outrun the affine ones, f is unbounded below, condition 3 of F(G, rho, Delta) fails, and the subgradient
method runs off to -infinity with the Moreau gradient pinned near G.

Usage: check_core.py [--trials N]
"""
from __future__ import annotations

import argparse
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wco_core import WeaklyConvexMax, moreau  # noqa: E402


def instance(seed: int, d: int = 5, k: int = 6, rho: float = 1.0, scale: float = 0.5) -> WeaklyConvexMax:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, d))
    a /= np.linalg.norm(a, axis=1, keepdims=True) / scale
    s = rng.uniform(0.2 * rho, rho, size=k)
    gamma = float(np.max(np.linalg.norm(a, axis=1) + s)) * 1.2
    return WeaklyConvexMax(a, rng.uniform(0.3, 1.2, size=k), rng.normal(size=(k, d)), s, rho, gamma)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trials', type=int, default=4)
    args = parser.parse_args()
    rng = np.random.default_rng(12345)
    good = True

    for seed in range(args.trials):
        f = instance(seed)
        d, rho = f.dimension, f.rho

        violation = 0.0
        ratio = 0.0
        for _ in range(2000):
            p, q = rng.normal(size=d) * 2.0, rng.normal(size=d) * 2.0
            g = lambda z: f.value(z) + 0.5 * rho * float(z @ z)  # noqa: E731
            violation = max(violation, g((p + q) / 2) - 0.5 * (g(p) + g(q)))
            ratio = max(ratio, abs(f.value(p) - f.value(q)) / float(np.linalg.norm(p - q)))

        x = rng.normal(size=d)
        ours = moreau(f, x)
        from scipy.optimize import minimize  # noqa: PLC0415  (only this check needs it)
        best = None
        for start in (x, np.zeros(d), rng.normal(size=d)):
            w0 = np.concatenate([start, [f.value(start)]])
            r = minimize(lambda w: w[d] + rho * float((x - w[:d]) @ (x - w[:d])), w0, method='SLSQP',
                         constraints=[{'type': 'ineq', 'fun': (lambda w, i=i: w[d] - f.pieces(w[:d])[i])}
                                      for i in range(len(f.b))],
                         options={'maxiter': 800, 'ftol': 1e-14})
            if r.success and (best is None or r.fun < best):
                best = float(r.fun)

        start = np.zeros(d)
        first = moreau(f, start)['grad_norm']
        z = start.copy()
        for t in range(1, 2001):
            z = z - (0.2 / np.sqrt(t)) * f.subgradient(z)
        last = moreau(f, z)['grad_norm']

        checks = [('rho-weakly convex', violation <= 1e-9, f'worst midpoint violation {violation:+.2e}'),
                  ('G-Lipschitz', ratio <= f.lipschitz_bound() + 1e-9,
                   f'measured {ratio:.4f} <= declared {f.lipschitz_bound():.4f}'),
                  ('Moreau matches SLSQP', abs(ours['envelope'] - best) <= 1e-8,
                   f'{ours["envelope"]:.10f} vs {best:.10f}'),
                  ('the measurement comes down', last < first / 10.0,
                   f'{first:.4f} -> {last:.4f} in 2000 subgradient steps')]
        print(f'seed {seed}  (G <= {f.lipschitz_bound():.3f}, Delta = {f.initial_gap():.3f})')
        for name, ok, detail in checks:
            good &= ok
            print(f'  {"PASS" if ok else "FAIL"}  {name:26s} — {detail}')
    print('\nall checks passed' if good else '\nsome checks failed')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
