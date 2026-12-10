"""Runs candidate coordinate methods against the generated instances and reports the task's error E.

The calibration question is the same as everywhere else: do the two budget regimes bind, do the six
families differ, and does the strong method actually beat the weak one by enough to leave a usable band.

Methods, all metering one coordinate-derivative call per oracle use:
  uniform_cd        uniform coordinate descent with the (H_0, H_1) step, the field's simple classic method
  lipschitz_cd      coordinate sampling proportional to the per-coordinate curvature L_i
  accel_uniform     Nesterov-Stich style acceleration on uniformly sampled coordinates, with the
                    curvature correction the (H_0, H_1) class needs (Lobanov Algorithm 2 in spirit)
  accel_nonuniform  the same with sampling proportional to sqrt(L_i), the S_1/2 rule

Usage: calibrate.py INSTANCES_JSON [--methods a,b,c]
"""
from __future__ import annotations

import argparse
import json
import sys

from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdo_core import CoshRidgeSum  # noqa: E402

ERROR_CAP = 6.0


def load(sp: dict) -> CoshRidgeSum:
    return CoshRidgeSum(np.asarray(sp['a']), np.asarray(sp['b']), sp['mu'])


def coordinate_curvature(f: CoshRidgeSum) -> np.ndarray:
    """L_i at the origin: the diagonal of the Hessian, which a method may estimate but not read."""
    return np.maximum(np.diag(f.hessian(np.zeros(f.dimension))), 1e-12)


class Budget:
    """The step rule, using only what the oracle actually hands over.

    The first version read f(x) and f* at every step to form the gap. A submission has neither: the
    coordinate oracle returns one partial derivative and nothing else, and f* is what the task is
    measuring. Anchors measured that way would be measured with illegal information.

    What is legal is the paper's own schedule: start from the declared bound Delta_0 on the initial gap
    and halve it on a geometric restart, so the step 1 / (H_0 + H_1 Delta_k) uses declared constants only.
    """

    def __init__(self, sp: dict):
        self.h0, self.h1 = sp['H0'], sp['H1']
        self.delta = sp['gap_at_origin']          # declared to the solver in init as Delta_0
        self.per_phase = max(1, sp['T'] // 12)    # 12 geometric phases over the budget
        self.used = 0

    def step(self) -> float:
        self.used += 1
        if self.used % self.per_phase == 0:
            self.delta *= 0.5
        return 1.0 / (self.h0 + self.h1 * self.delta)


def _step(f: CoshRidgeSum, x: np.ndarray, sp: dict) -> float:   # kept for the probe scripts
    gap = max(0.0, f.value(x) - sp['f_star'])
    return 1.0 / (sp['H0'] + sp['H1'] * gap)


def uniform_cd(f, sp, rng):
    d, T = sp['d'], sp['T']
    budget, x = Budget(sp), np.zeros(d)
    for t in range(T):
        i = int(rng.integers(d))
        x[i] -= budget.step() * f.partial(x, i)
    return x


def lipschitz_cd(f, sp, rng):
    d, T = sp['d'], sp['T']
    p = coordinate_curvature(f)
    p = p / p.sum()
    budget, x = Budget(sp), np.zeros(d)
    for t in range(T):
        i = int(rng.choice(d, p=p))
        x[i] -= budget.step() * f.partial(x, i)
    return x


def _accelerated(f, sp, rng, probs):
    """One coordinate call per iteration, shared by the two accelerated variants.

    The auxiliary sequence must be debiased by the sampling probability, so the coordinate estimate has
    the full gradient as its expectation: the weight is 1 / (d^2 p_i), which is 1/d under uniform
    sampling and recovers the textbook scheme there.

    This was wrong in the first version, which hard-coded 1/d for both variants. The symptom was that
    non-uniform sampling lost to uniform even on axis_skew, the family built for it to win on. Measured
    on those samples: weight p_i gives 4.515, weight 1/d gives 4.352, and 1/(d^2 p_i) gives 3.777
    against uniform's 3.811 -- only the unbiased one puts non-uniform ahead, which is what the theory says.
    """
    d, T = sp['d'], sp['T']
    p = probs if probs is not None else np.full(d, 1.0 / d)
    budget = Budget(sp)
    x = np.zeros(d)
    v = np.zeros(d)
    for t in range(T):
        i = int(rng.choice(d, p=p))
        step = budget.step()
        theta = 2.0 / (t + 2.0)
        y = (1.0 - theta) * x + theta * v
        g = f.partial(y, i)
        x = (1.0 - theta) * x + theta * v
        x[i] -= step * g
        v[i] -= step * g / max(theta, 1e-12) / (d * d * p[i])
    return x if f.value(x) <= f.value(v) else v


def accel_uniform(f, sp, rng):
    return _accelerated(f, sp, rng, None)


def accel_nonuniform(f, sp, rng):
    p = np.sqrt(coordinate_curvature(f))
    return _accelerated(f, sp, rng, p / p.sum())


METHODS = {'uniform_cd': uniform_cd, 'lipschitz_cd': lipschitz_cd,
           'accel_uniform': accel_uniform, 'accel_nonuniform': accel_nonuniform}


def error(gap: float, start: float) -> float:
    if not np.isfinite(gap) or gap <= 0:
        return 0.0
    return float(min(ERROR_CAP, max(0.0, np.log10(max(gap, 1e-18) / max(start, 1e-18)) + ERROR_CAP)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instances', type=Path)
    ap.add_argument('--methods', default=','.join(METHODS))
    args = ap.parse_args()
    specs = json.loads(args.instances.read_text())['instances']
    families = sorted({s['family'] for s in specs})

    print(f'{"method":<18}{"E":>7}   ' + '  '.join(f'{f:>11}' for f in families) + '    tight/moderate')
    for name in args.methods.split(','):
        solver = METHODS[name]
        cells, by_regime = defaultdict(list), defaultdict(list)
        for sp in specs:
            f = load(sp)
            x = solver(f, sp, np.random.default_rng(sp['seed']))
            e = error(f.value(x) - sp['f_star'], sp['gap_at_origin'])
            cells[(sp['family'], sp['regime'])].append(e)
            by_regime[sp['regime']].append(e)
        per_family_cells = defaultdict(list)
        for (fam, _), v in sorted(cells.items()):
            per_family_cells[fam].append(float(np.mean(v)))
        per_family = {k: float(np.mean(v)) for k, v in per_family_cells.items()}
        E = float(np.mean(list(per_family.values())))
        regimes = '  '.join(f'{r}={np.mean(v):.3f}' for r, v in sorted(by_regime.items()))
        print(f'{name:<18}{E:7.4f}   ' + '  '.join(f'{per_family[f]:11.4f}' for f in families)
              + f'    {regimes}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
