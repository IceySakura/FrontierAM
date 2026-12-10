"""Checks the instance class really is the class the task claims, and that the scored quantity is computable.

Four things have to hold before this can be a task at all, the same four that caught a dead class in
weakly-convex-oracle:

  1. the instances are convex,
  2. they satisfy ||grad^2 f(x)|| <= H_0 + H_1 (f(x) - f*) for the declared (H_0, H_1) -- and the bound is
     not vacuous, i.e. the curvature really does grow with the gap rather than being bounded outright,
  3. f* is computed correctly, since the whole program score is f(x_N) - f*,
  4. the measurement comes down under a plain coordinate method, so there is something to be better at.

Check 2 has two halves on purpose. A class whose curvature is bounded is L-smooth, the task's question
does not exist there, and every bound of the form H_0 + H_1 (f - f*) holds trivially.

Usage: check_core.py [--trials N]
"""
from __future__ import annotations

import argparse
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdo_core import CoshRidgeSum  # noqa: E402


def instance(seed: int, d: int = 20, m: int = 40, scale: float = 0.6, mu: float = 0.05) -> CoshRidgeSum:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(m, d)) / np.sqrt(d) * scale
    return CoshRidgeSum(a, rng.normal(size=m) * 0.5, mu)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(991)
    good = True

    for seed in range(args.trials):
        f = instance(seed)
        d = f.dimension
        xstar, fstar = f.minimum()
        H0, H1 = f.smoothness_constants()

        convex, satisfied, ratios = True, True, []
        for _ in range(400):
            x = xstar + rng.normal(size=d) * rng.uniform(0.2, 2.5)
            hess = f.hessian(x)
            eig = float(np.linalg.eigvalsh(hess)[0])
            top = float(np.linalg.eigvalsh(hess)[-1])
            gap = f.value(x) - fstar
            convex &= eig >= -1e-9
            satisfied &= top <= H0 + H1 * gap + 1e-7
            ratios.append(top)

        grad = f.gradient(xstar)
        coord = np.array([f.partial(xstar + 0.3, i) for i in range(d)])
        full = f.gradient(xstar + 0.3)

        # a plain randomised coordinate method, step 1/(d * top curvature seen)
        x = np.zeros(d)
        start = f.value(x) - fstar
        step_rng = np.random.default_rng(7)
        for t in range(4000):
            i = int(step_rng.integers(d))
            x[i] -= f.partial(x, i) / (H0 + H1 * max(0.0, f.value(x) - fstar) + 1e-12)
        end = f.value(x) - fstar

        checks = [('convex', convex, 'min eigenvalue >= 0 at 400 random points'),
                  ('(H_0, H_1)-smooth', satisfied, f'H_0={H0:.3f}, H_1={H1:.3f} hold at 400 points'),
                  ('curvature really grows', max(ratios) / min(ratios) > 3.0,
                   f'top curvature spans {min(ratios):.3f} to {max(ratios):.3f}, ratio {max(ratios)/min(ratios):.1f}x'),
                  ('f* is a minimum', float(np.linalg.norm(grad)) < 1e-8,
                   f'||grad f(x*)|| = {np.linalg.norm(grad):.2e}'),
                  ('coordinate oracle matches the gradient', float(np.max(np.abs(coord - full))) < 1e-10,
                   f'max |partial_i - grad_i| = {np.max(np.abs(coord - full)):.2e}'),
                  ('the measurement comes down', end < start / 10.0,
                   f'{start:.4f} -> {end:.6f} in 4000 coordinate steps')]
        print(f'seed {seed}  (d={d}, f*={fstar:.6f})')
        for name, ok, detail in checks:
            good &= bool(ok)
            print(f'  {"PASS" if ok else "FAIL"}  {name:36s} — {detail}')
    print('\nall checks passed' if good else '\nsome checks failed')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
