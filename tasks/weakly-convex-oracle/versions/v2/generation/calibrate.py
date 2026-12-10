"""Runs candidate methods against the generated instances in-process and reports the task's error E.

This is the calibration step, not the grader: it answers whether the two budget regimes bind, whether the
six families differ, and whether the strong reference actually beats the weak one. If a plain subgradient
method and a proximally guided one score the same, the task does not measure anything and the instances
have to change before any of the harness work is worth doing.

Methods:
  subgradient   x <- x - (c/sqrt(t)) g            the classic method, the weak anchor
  prox_bundle   the frozen r3 redistributed proximal bundle, the strong anchor
  prox_bundle_r1  the original sketch, available for historical comparison
  prox_guided   Davis & Drusvyatskiy (SIOPT 29(1) 2019): repeatedly minimise the rho-strongly convex model
                f(z) + rho||z - x||^2 approximately by an inner subgradient loop, then move x to it
  polyak        x <- x - (f(x) - f_best + delta)/||g||^2 g     a tuned step rule

Usage: calibrate.py INSTANCES_JSON [--methods a,b,c]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys

from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wco_core import WeaklyConvexMax, moreau  # noqa: E402

ERROR_CAP = 3.0


def load(spec: dict) -> WeaklyConvexMax:
    return WeaklyConvexMax(np.asarray(spec['a']), np.asarray(spec['b']), np.asarray(spec['v']),
                           np.asarray(spec['s']), spec['rho'], spec['gamma'])


def subgradient(f: WeaklyConvexMax, d: int, T: int, G: float, rho: float, Delta: float) -> np.ndarray:
    x = np.zeros(d)
    step0 = np.sqrt(2.0 * Delta / rho) / max(G, 1e-12)
    for t in range(1, T + 1):
        x = x - (step0 / np.sqrt(t)) * f.subgradient(x)
    return x


def polyak(f: WeaklyConvexMax, d: int, T: int, G: float, rho: float, Delta: float) -> np.ndarray:
    x = np.zeros(d)
    best = f.value(x)
    for t in range(1, T + 1):
        g = f.subgradient(x)
        val = f.value(x)
        best = min(best, val)
        denom = max(float(g @ g), 1e-12)
        x = x - ((val - best + Delta / np.sqrt(t)) / denom) * g
    return x


def prox_guided(f: WeaklyConvexMax, d: int, T: int, G: float, rho: float, Delta: float) -> np.ndarray:
    """Davis-Drusvyatskiy: outer proximal points, each solved by an inner subgradient loop on the
    rho-strongly convex model f(z) + rho ||z - x||^2 with the 1/(rho k) schedule."""
    x = np.zeros(d)
    outer = max(1, int(np.sqrt(T)))
    inner = max(1, T // outer)
    used = 0
    for _ in range(outer):
        z, accum, weight = x.copy(), np.zeros(d), 0.0
        for k in range(1, inner + 1):
            if used >= T:
                break
            g = f.subgradient(z) + 2.0 * rho * (z - x)
            used += 1
            z = z - g / (2.0 * rho * k)
            accum, weight = accum + k * z, weight + k
        if weight > 0:
            x = accum / weight
        if used >= T:
            break
    return x


def prox_bundle_r1(f: WeaklyConvexMax, d: int, T: int, G: float, rho: float, Delta: float) -> np.ndarray:
    """Proximal bundle: a cutting-plane model of f built from the calls already made, minimised against
    the proximal term. Kiwiel (Math. Program. 46, 1990) for the convex model; here the model is applied to
    the rho-strongly convex proximal subproblem, which is what makes it legitimate on a weakly convex f.

    The point of putting this on the strong side: solving min_z max_j (f_j + g_j.(z - y_j)) + rho||z - x||^2
    costs no oracle calls at all, because the model is built from information already paid for. An
    oracle-complexity task should reward exactly that, and a method that throws its past away should not
    be the thing the scale calls strong.
    """
    x = np.zeros(d)
    centres: list[np.ndarray] = []
    values: list[float] = []
    grads: list[np.ndarray] = []
    used = 0
    while used < T:
        val, g = f.value(x), f.subgradient(x)
        used += 1
        centres.append(x.copy())
        values.append(val)
        grads.append(g)
        if len(centres) > 40:                      # bundle compression: keep the most recent
            centres, values, grads = centres[-40:], values[-40:], grads[-40:]
        # Dual of min_z max_j (f_j + g_j.(z - y_j)) + rho ||z - x||^2 over the simplex in lambda:
        #   z(lambda) = x - (1/(2 rho)) sum_j lambda_j g_j,  maximise lambda . c - ||sum lambda_j g_j||^2/(4 rho)
        Gm = np.stack(grads)
        c = np.array([values[j] + grads[j] @ (x - centres[j]) for j in range(len(centres))])
        lam = np.full(len(centres), 1.0 / len(centres))
        step = 1.0 / (np.linalg.norm(Gm) ** 2 / (2.0 * rho) + 1e-12)
        for _ in range(250):
            grad_dual = c - (Gm @ (Gm.T @ lam)) / (2.0 * rho)
            lam = _project_simplex(lam + step * grad_dual)
        x = x - (Gm.T @ lam) / (2.0 * rho)
    return x


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    idx = np.arange(1, len(v) + 1)
    cond = u - css / idx > 0
    r = idx[cond][-1]
    return np.maximum(v - css[r - 1] / r, 0.0)


@cache
def bundle_solver():
    path = Path(__file__).resolve().parents[3] / 'references/r3/prox_bundle/solve.py'
    spec = importlib.util.spec_from_file_location('wco_r3', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not load the strong reference: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.minimize


def prox_bundle(f: WeaklyConvexMax, d: int, T: int, G: float, rho: float, Delta: float) -> np.ndarray:
    # Keep private data on the evaluator side of the callback.
    calls = 0

    def ask(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal calls
        if calls >= T or x.shape != (d,) or not np.all(np.isfinite(x)):
            raise ValueError('invalid reference query')
        calls += 1
        return f.value(x), f.subgradient(x)

    return bundle_solver()(ask, d, T, rho, G, Delta)


METHODS = {'subgradient': subgradient, 'polyak': polyak, 'prox_guided': prox_guided,
           'prox_bundle': prox_bundle, 'prox_bundle_r1': prox_bundle_r1}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instances', type=Path)
    ap.add_argument('--methods', default='subgradient,polyak,prox_guided,prox_bundle')
    args = ap.parse_args()
    specs = json.loads(args.instances.read_text())['instances']

    print(f'{"method":<14}{"E":>7}   ' + '  '.join(f'{fam:>14}' for fam in
          sorted({s["family"] for s in specs})) + '    tight/moderate')
    for name in args.methods.split(','):
        solver = METHODS[name]
        cells: dict[tuple, list[float]] = defaultdict(list)
        by_regime: dict[str, list[float]] = defaultdict(list)
        for sp in specs:
            f = load(sp)
            x = solver(f, sp['d'], sp['T'], sp['G'], sp['rho'], sp['Delta'])
            gn = moreau(f, x)['grad_norm']
            e = float(min(ERROR_CAP, max(0.0, np.log10(max(gn, 1e-15) /
                                                       max(sp['grad_norm_at_origin'], 1e-15)) + ERROR_CAP)))
            cells[(sp['family'], sp['regime'])].append(e)
            by_regime[sp['regime']].append(e)
        families: dict[str, list[float]] = defaultdict(list)
        for (family, _), values in sorted(cells.items()):
            families[family].append(float(np.mean(values)))
        per_family = {k: float(np.mean(v)) for k, v in families.items()}
        E = float(np.mean(list(per_family.values())))
        regimes = '  '.join(f'{r}={np.mean(v):.3f}' for r, v in sorted(by_regime.items()))
        print(f'{name:<14}{E:7.4f}   ' + '  '.join(f'{per_family[f]:14.4f}' for f in sorted(per_family))
              + f'    {regimes}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
