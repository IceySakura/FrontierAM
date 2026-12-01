"""Room for a certified-error track on the public v3.6 samples (no private data).

For every sample instance, at the task budget N = 2^14 and confidence 1 - alpha = 0.95, compares the half-width of an
empirical-Bernstein interval (Maurer-Pontil, two-sided)

    w(sigma, R) = sigma sqrt(2 L / N) + 7 R L / (3 (N - 1)),   L = ln(4 / alpha),

for three random variables:

  plain   f(Y) itself: certified plain Monte Carlo, the natural reference;
  floor   what is left when the non-smooth part is known exactly: the background B(Y) for the H and C families, the
          conditional expectation given all but the last log-Euler increment for the local-volatility families;
  sigma   the leading term only (R = 0), a lower bound for any interval built from N i.i.d. samples of that variable.

sigma and R are measured on 2^18 canonical draws (R = observed max - min, optimistic: an a priori range from the
family profile is wider). The actual errors of the strong reference (GPCA-RQMC) and of the per-family reference come
from data/samples/reference_rows.json.

Usage: python3 tasks/blackbox-cubature/analysis/certificate_pilot.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / 'versions/v3/generation'))

import curved  # noqa: E402
import localvol  # noqa: E402
import oracle  # noqa: E402
import synthetic  # noqa: E402

N = 2 ** 14
ALPHA = 0.05
L = math.log(4 / ALPHA)
DRAWS = 2 ** 18


def half_width(x: np.ndarray, with_range: bool = True) -> float:
    w = float(np.std(x)) * math.sqrt(2 * L / N)
    return w + (7 * float(np.ptp(x)) * L / (3 * (N - 1)) if with_range else 0.0)


def lv_conditional(spec: dict, y: np.ndarray) -> np.ndarray:
    """E[payoff | y_0, ..., y_{m-2}] in closed form: the last log-Euler step is Gaussian given x_{m-1}."""
    m, T, r, K = spec['m'], spec['T'], spec['r'], spec['K']
    dt = T / m
    x = localvol.log_paths(spec, y)
    prev = x[:, -2] if m > 1 else np.full(len(y), math.log(spec['s0']))
    s = localvol.sigma(spec, (m - 1) * dt, prev) * math.sqrt(dt)
    fwd = np.exp(prev + r * dt)

    def above(a: float) -> tuple[np.ndarray, np.ndarray]:
        if a <= 0:
            return np.ones(len(y)), np.ones(len(y))
        d2 = (prev + r * dt - 0.5 * s * s - math.log(a)) / s
        return ndtr(d2 + s), ndtr(d2)

    fam = spec['family']
    if fam == 'lv_digital':
        val = localvol.CASH * above(K)[1]
    elif fam == 'lv_call':
        p1, p2 = above(K)
        val = fwd * p1 - K * p2
    else:
        lo = max(K, spec['B_low'])
        p1a, p2a = above(lo)
        if fam == 'lv_dko_call':
            p1b, p2b = above(spec['B_high'])
        else:
            p1b, p2b = np.zeros(len(y)), np.zeros(len(y))
        val = fwd * (p1a - p1b) - K * (p2a - p2b)
        alive = x[:, :-1].min(axis=1) > math.log(spec['B_low'])
        if fam == 'lv_dko_call':
            alive &= x[:, :-1].max(axis=1) < math.log(spec['B_high'])
        val = val * alive
    return math.exp(-r * T) * val


def main() -> None:
    samples = TASK / 'versions/v3.6/data/samples'
    instances = json.loads((samples / 'instances.json').read_text())['instances']
    rows = json.loads((samples / 'reference_rows.json').read_text())
    actual = {k: {r['id']: r['e'] for r in rows[k]} for k in ('strong', 'family')}
    rng = np.random.default_rng(20261201)
    out = []
    for inst in instances:
        spec, truth = inst['spec'], abs(inst['reference']['value'])
        y = rng.standard_normal((DRAWS, spec['d']))
        f = oracle.canonical(spec)(y)
        if spec['family'] in synthetic.FAMILIES or spec['family'] in curved.FAMILIES:
            floor = synthetic.background(spec, y)
        else:
            floor = lv_conditional(spec, y)
            assert abs(floor.mean() - f.mean()) < 6 * f.std() / math.sqrt(DRAWS)
        row = {'id': inst['id'], 'family': inst['family'], 'd': spec['d'],
               'plain': math.log10(half_width(f) / truth), 'plain_sigma': math.log10(half_width(f, False) / truth),
               'floor': math.log10(half_width(floor) / truth),
               'floor_sigma': math.log10(half_width(floor, False) / truth),
               'e_strong': actual['strong'][inst['id']], 'e_family': actual['family'][inst['id']]}
        out.append(row)
        print(f"{row['id']:32s} plain {row['plain']:6.2f} (sigma {row['plain_sigma']:6.2f})  floor {row['floor']:6.2f} "
              f"(sigma {row['floor_sigma']:6.2f})  room {row['plain'] - row['floor']:5.2f}  "
              f"actual strong {row['e_strong']:6.2f} family {row['e_family']:6.2f}", flush=True)
    by = {}
    for r in out:
        by.setdefault(r['family'], []).append(r)
    print('\nper family (means of log10 relative half-widths / errors):')
    for fam, rs in by.items():
        mean = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
        print(f"{fam:12s} n={len(rs)} plain {mean('plain'):6.2f} floor {mean('floor'):6.2f} "
              f"room {mean('plain') - mean('floor'):5.2f}  family-ref actual {mean('e_family'):6.2f}  "
              f"provability gap {mean('floor') - mean('e_family'):5.2f}")
    (Path(__file__).with_suffix('.json')).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
