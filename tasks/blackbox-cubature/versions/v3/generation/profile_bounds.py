"""Geometric bounds behind the v3.8 family profiles (versions/v3.8/workspace/FAMILY_PROFILES.md): for every instance of
the counted families in the given sets, the quantities the profiles bound, and their range per family. The profiles
state rounded-up bounds; this script checks that every instance satisfies them (exit status 1 otherwise).

Quantities (canonical coordinates y = Qz; none of them is visible to a solver):
  background   beta0 = E B, the sup of |B - beta0| (bound beta1 (prod(1 + c_i) - prod(1 - c_i))), and bounds on the
               first and second directional derivatives (see background())
  stars        |c|, p, the oscillation of log R over the sphere, bounds on its sphere gradient and Hessian, R range
  graphs       sup |h - h0|, sup |grad h|, sup ||Hess h|| (feature sums), h0, slope, eps, p
  options      sigma range, sup of its first three log-price derivatives, of d sigma / dt and of the mixed
               derivative, T, r, K / s0

Usage: profile_bounds.py [--sets samples public private] [--data versions/v3.6/data] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import curved
import localvol

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]

# the bounds stated in the profiles (the check fails if an instance violates one)
STAR_SHAPE = {'logR_osc': 2.5, 'grad_logR': 11.0, 'hess_logR': 100.0, 'R': (0.1, 14.0)}
GRAPH_SHAPE = {'h_dev': 5.0, 'grad_h': 7.0, 'hess_h': 15.0}
PROFILE = {
    'background': {'beta0': (1.0, 2.0), 'dev_sup': 6.0, 'grad': 4.0, 'hess': 8.0},
    'C1': {**STAR_SHAPE, 'c_norm': (0.0, 1.5), 'p': (0.15, 0.6), 'alpha': (0.5, 1.5), 'w_norm': (0.1, 0.5)},
    'C1t': {**STAR_SHAPE, 'c_norm': (1.5, 3.0), 'p': (1e-3, 1e-2), 'a': (0.5, 1.5)},
    'C2': {**STAR_SHAPE, 'c_norm': (0.0, 1.5), 'p': (0.2, 0.6), 'alpha': (1.0, 3.0)},
    'C3': {**GRAPH_SHAPE, 'h0': (-0.5, 0.5), 'alpha': (0.5, 1.5)},
    'C4': {**GRAPH_SHAPE, 'h0': (-0.5, 0.5), 'alpha': (0.5, 1.5), 'slope': (1.5, 3.0)},
    'C5': {**GRAPH_SHAPE, 'p': (1e-3, 1e-2), 'a': (0.5, 1.5)},
    'C6': {**GRAPH_SHAPE, 'h0': (-1.0, 1.0), 'alpha': (2.0, 5.0), 'eps': (0.1, 0.3)},
    'H3': {'m_norm': (0.0, 1.5), 'p': (0.15, 0.6), 'aniso': 9.0, 'alpha': (0.5, 1.5), 'w_norm': (0.1, 0.5)},
    'H3t': {'m_norm': (1.5, 3.0), 'p': (1e-3, 1e-2), 'aniso': 9.0, 'a': (0.5, 1.5)},
    'lv_call': {'sigma': (0.08, 0.9), 'dsigma_dx': 2.5, 'd2sigma_dx2': 30.0, 'd3sigma_dx3': 800.0, 'dsigma_dt': 0.25,
                'd2sigma_dtdx': 1.5, 'T': (0.5, 1.5), 'r': (0.0, 0.08), 'K': (0.9, 1.35)},
    'lv_digital': {'sigma': (0.08, 0.9), 'dsigma_dx': 2.5, 'd2sigma_dx2': 30.0, 'd3sigma_dx3': 800.0, 'dsigma_dt': 0.25,
                   'd2sigma_dtdx': 1.5, 'T': (0.5, 1.5), 'r': (0.0, 0.08), 'K': (1.0, 1.5)},
}


def background(spec: dict) -> dict:
    """Along a line y + t u (|u| = 1), B - const = beta1 prod_i (1 + c_i cos(a_i t + b_i)) with a_i = om_i (V u)_i, so
    |B'| <= beta1 prod(1 + c) sum_i c_i |a_i| and |B''| <= beta1 prod(1 + c) (sum_i c_i a_i^2 + (sum_i c_i |a_i|)^2);
    sum_i c_i |a_i| <= sqrt(sum (c_i om_i)^2) and sum_i c_i a_i^2 <= max_i c_i om_i^2."""
    d = spec['d']
    c = spec['c0'] / np.arange(1, d + 1)
    om = np.asarray(spec['om'])
    amp = spec['beta1'] * float(np.prod(1 + c))
    lam = float(np.sqrt(np.sum((c * om) ** 2)))
    return {'beta0': spec['beta0'], 'dev_sup': float(spec['beta1'] * (np.prod(1 + c) - np.prod(1 - c))),
            'grad': amp * lam, 'hess': amp * (float(np.max(c * om * om)) + lam * lam)}


def _feature_sums(fn: dict) -> tuple[float, float, float]:
    amp, om = np.abs(np.asarray(fn['amp'])), np.linalg.norm(np.asarray(fn['omega']), axis=1)
    return float(amp.sum()), float((amp * om).sum()), float((amp * om * om).sum())


def star(spec: dict, grid: int = 801) -> dict:
    s = spec['s']
    t = np.linspace(-s, s, grid)
    v = np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)
    v = v[np.linalg.norm(v, axis=1) <= s]
    rho = curved.feature(spec['rho'], v)
    _, g1, g2 = _feature_sums(spec['rho'])
    # log R(u) = log r0 + rho(s P u), P the projection on the first two coordinates: on the unit sphere the gradient is
    # at most s |grad rho| and the Hessian at most s^2 |Hess rho| + s |grad rho| (the sphere's curvature term)
    out = {'c_norm': float(np.linalg.norm(spec['c'])), 'p': spec['p'], 'logR_osc': float(rho.max() - rho.min()),
           'grad_logR': s * g1, 'hess_logR': s * s * g2 + s * g1,
           'R': (float(spec['r0'] * math.exp(rho.min())), float(spec['r0'] * math.exp(rho.max()))), 'k': spec['k']}
    if spec['family'] == 'C1':
        out.update(alpha=spec['alpha'], w_norm=float(np.linalg.norm(spec['w'])))
    elif spec['family'] == 'C1t':
        out['a'] = spec['alpha'] * spec['p']
    else:
        out['alpha'] = spec['alpha']
    return out


def graph(spec: dict) -> dict:
    fam = spec['family']
    fns = [spec['h1'], spec['h2']] if fam == 'C4' else [spec['h']]
    sums = [_feature_sums(fn) for fn in fns]
    out = {'h_dev': max(x[0] for x in sums), 'grad_h': max(x[1] for x in sums), 'hess_h': max(x[2] for x in sums)}
    if fam != 'C5':
        out['h0'] = max((fn['h0'] for fn in fns), key=abs)
    if fam == 'C5':
        out.update(p=spec['p'], a=spec['alpha'] * spec['p'], h0=spec['h']['h0'])
    else:
        out['alpha'] = spec['alpha']
    if fam == 'C4':
        out['slope'] = spec['slope']
    if fam == 'C6':
        out['eps'] = spec['eps']
    return out


def quadric(spec: dict) -> dict:
    form = spec['forms'][0]
    lam = np.broadcast_to(np.asarray(form['lam'], float), (form['idx'][1] - form['idx'][0],))
    out = {'m_norm': float(np.linalg.norm(form['m'])), 'p': spec['p'], 'aniso': float(lam.max() / lam.min()),
           'k': spec['k']}
    if spec['family'] == 'H3':
        out.update(alpha=spec['alpha'], w_norm=float(np.linalg.norm(spec['w'])))
    else:
        out['a'] = spec['alpha'] * spec['p']
    return out


def option(spec: dict) -> dict:
    """sigma and its derivatives (finite differences on a fine grid over 6 standard deviations of the log-price at the
    largest volatility, 41 dates)."""
    T = spec['T']
    x = np.log(spec['s0']) + np.linspace(-6, 6, 4001) * 0.9 * math.sqrt(T)
    ts = np.linspace(0.0, T, 41)
    sig = np.stack([localvol.sigma(spec, t, x) for t in ts])
    dx, dt = x[1] - x[0], ts[1] - ts[0]
    out = {'sigma': (float(sig.min()), float(sig.max())), 'T': T, 'r': spec['r'], 'K': spec['K'] / spec['s0'],
           'm': spec['m']}
    deriv = sig
    for order, key in ((1, 'dsigma_dx'), (2, 'd2sigma_dx2'), (3, 'd3sigma_dx3')):
        deriv = np.gradient(deriv, dx, axis=1)
        out[key] = float(np.abs(deriv[:, 8:-8]).max())
    dsdt = np.gradient(sig, dt, axis=0)
    out['dsigma_dt'] = float(np.abs(dsdt).max())
    out['d2sigma_dtdx'] = float(np.abs(np.gradient(dsdt, dx, axis=1)[:, 8:-8]).max())
    return out


def measure(spec: dict) -> dict:
    fam = spec['family']
    if fam in curved.STAR:
        return star(spec)
    if fam in curved.FAMILIES:
        return graph(spec)
    if fam in ('H3', 'H3t'):
        return quadric(spec)
    return option(spec)


def violations(fam: str, row: dict) -> list[str]:
    bad = []
    for key, bound in PROFILE.get(fam, {}).items():
        if key not in row:
            continue
        value = row[key]
        if isinstance(bound, tuple):
            lo, hi = bound
            vals = value if isinstance(value, tuple) else (value, value)
            if vals[0] < lo - 1e-12 or vals[1] > hi + 1e-12:
                bad.append(f'{key}={value} outside [{lo}, {hi}]')
        elif value > bound:
            bad.append(f'{key}={value:.4g} > {bound}')
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sets', nargs='+', default=['samples', 'public', 'private'])
    parser.add_argument('--data', default=str(TASK / 'versions/v3.6/data'))
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    ranges: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: [math.inf, -math.inf]))
    failures = []
    for name in args.sets:
        for inst in json.loads((Path(args.data) / name / 'instances.json').read_text())['instances']:
            fam, spec = inst['family'], inst['spec']
            if fam not in PROFILE:
                continue
            rows = {'background': background(spec)} if fam not in localvol.FAMILIES else {}
            rows[fam] = measure(spec)
            for group, row in rows.items():
                for bad in violations(group, row):
                    failures.append(f'{inst["id"]} {group}: {bad}')
                for key, value in row.items():
                    lo, hi = (value if isinstance(value, tuple) else (value, value))
                    r = ranges[group if group == fam else f'{fam}/background'][key]
                    r[0], r[1] = min(r[0], lo), max(r[1], hi)
    summary = {group: {k: v for k, v in sorted(keys.items())} for group, keys in sorted(ranges.items())}
    for group, keys in summary.items():
        print(group, '  '.join(f'{k}=[{v[0]:.4g}, {v[1]:.4g}]' for k, v in keys.items()))
    if args.json:
        args.json.write_text(json.dumps({'sets': args.sets, 'ranges': summary, 'profile': PROFILE,
                                         'failures': failures}, indent=1) + '\n')
    for line in failures:
        print('VIOLATION', line)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
