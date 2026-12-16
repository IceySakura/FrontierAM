"""Simple-method stress tests on feedback pools only. These are not program scores or tuning targets."""
import argparse
import functools
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.experiment_panel import read
from scripts.seal.experiment_challenges import STUDIES, directory
from scripts.seal.experiment_variants import PLANS, home


@functools.lru_cache(maxsize=16)
def gauss(n):
    x, w = roots_legendre(n)
    return (x+1) / 2, w / 2


def cube_probes(d, seed, values):
    """No method gets labels, an instance identifier, or any observations from another method."""
    center = np.full((1, d), .5)
    n = int(2048**(1/d))
    x, w = gauss(n)
    grid = np.stack(np.meshgrid(*([x]*d), indexing='ij'), axis=-1).reshape(-1, d)
    weights = np.prod(np.array(np.meshgrid(*([w]*d), indexing='ij')), axis=0).ravel()
    m = 2047 // d
    nodes, coeffs = gauss(m)
    cuts = np.full((d, m, d), .5)
    cuts[np.arange(d), :, np.arange(d)] = nodes

    def query(points):
        if not 0 < len(points) <= 2048 or not ((0. <= points) & (points <= 1.)).all():
            raise ValueError('probe budget or bounds')
        return np.concatenate([values(points[i:i+512]) for i in range(0, len(points), 512)])

    y = query(np.vstack([center, cuts.reshape(-1, d)]))
    return {'center': y[0], 'axis': (y[1:].reshape(d, m) @ coeffs).sum() - (d-1)*y[0],
            'tensor': weights @ query(grid), 'mc': query(np.random.default_rng(seed).random((2048, d))).mean(),
            'sobol': query(qmc.Sobol(d, seed=seed).random_base2(11)).mean()}


def limit_probes(data):
    order = np.argsort(data['x'])
    x, y = (np.asarray(data[k])[order] for k in ('x', 'y'))

    def richardson(p):
        return y[0] + (y[0] - y[1]) / np.expm1(p * np.log(x[1] / x[0]))

    # Infer p from three noiseless levels when there is a positive real root in the search interval.
    def residual(p):
        return ((y[1] - y[0]) * np.expm1(p * np.log(x[2] / x[0]))
                - (y[2] - y[0]) * np.expm1(p * np.log(x[1] / x[0])))

    power = brentq(residual, .05, 10.) if residual(.05) * residual(10.) < 0 else 1.
    differences = x[:, None] - x[None, :]
    np.fill_diagonal(differences, -x)
    coeffs = (-x[None, :] / differences).prod(axis=1)
    return {'finest': y[0], 'rich1': richardson(1), 'rich2': richardson(2),
            'polynomial': coeffs @ y, 'power3': richardson(power)}


def evaluate(family, version, pool):
    if family == 'blackbox-cubature':
        path = ROOT / 'tasks' / family / 'versions' / version / 'data/private/grader/oracle.py'
        spec = importlib.util.spec_from_file_location('feedback_oracle', path)
        oracle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(oracle)
        for case in read(pool / 'cases.json')['cases']:
            target = oracle.exact(case)
            estimates = cube_probes(case['dimension'], case['seed'], functools.partial(oracle.values, case))
            yield case['case_id'], target, abs(target), estimates
    else:
        for case in sorted(pool.glob('case_*')):
            target = read(case / 'truth.json')['truth']
            yield case.name, target, max(1., abs(target)), limit_probes(read(case / 'input.json'))


def improved(candidate, controls):
    def passes(row):
        return sum(row['passed'].values()) / (len(row['passed']) * row['n'])

    return all(passes(candidate) < passes(c) and candidate['none_pass']/candidate['n'] > c['none_pass']/c['n']
               for c in controls)


def confirm_limit(root, probes, threshold):
    """Use the unmodified v2 r4 winner, separately from retuning on the new public examples."""
    path = ROOT / 'tasks/continuum-estimation/references/r4/source/reference.py'
    spec = importlib.util.spec_from_file_location('extrapolation_r4', path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    losses = {}
    for key, simple in probes.items():
        folder = root / 'feedback' / key
        prediction = ref.estimate(**read(folder / 'input.json'))
        truth = read(folder / 'truth.json')['truth']
        losses[key] = [simple['rich1'], abs(prediction - truth) / max(1., abs(truth))]
    data = np.asarray(list(losses.values()))
    if not np.isfinite(data).all():
        raise ValueError('invalid r4 prediction')
    u, w = 12 + np.log10(np.clip(data, 1e-12, 1.)).mean(axis=0)
    if not 0 < w < u:
        raise ValueError('r4 does not separate from first-order Richardson')
    result = dict(split='feedback', method='r4 vs first order Richardson; pinned host accuracy only',
                  U=u, W=w, raw='E=12+mean(log10(clip(err,1e-12,1)))',
                  mapping='E>=U:0; W<=E<U:50*(U-E)/(U-W); E<W:100-50*E/W',
                  weak=0, strong=50, maximum=100, hits=int((data[:, 1] <= threshold).sum()),
                  wins=int((data[:, 1] < data[:, 0]).sum()),
                  new_hits=sum(int(err <= threshold < min(probes[k].values())) for k, (_, err) in losses.items()))
    print(json.dumps(result), flush=True)
    target = root / 'controls/r4/feedback-check.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(result, relative_errors=losses), indent=1, allow_nan=False) + '\n')


def check(family, *, coupled=False):
    current, prior = PLANS[family][:2]
    challenge, sizes = STUDIES[family]
    threshold = 1e-4 if family == 'blackbox-cubature' else 1e-6
    result = dict(family=family, scope='feedback only; not official scores', threshold=threshold, pools={})
    pools = [(current, ROOT / 'tasks' / family / 'versions' / current / 'data/public', 128),
             (prior, home(family) / 'feedback', PLANS[family][2][1]),
             (challenge, directory(family) / 'feedback', sizes[1])]
    if coupled:
        root = directory(family, 'coupled')
        result = read(directory(family) / 'comparison-screen.json')
        pools = [(challenge, root / 'feedback', sizes[1])]
    else:
        root = directory(family)
    for version, pool, expected in pools:
        observations = {}
        for key, t, scale, estimates in evaluate(family, version, pool):
            if key in observations or not all(math.isfinite(z) for z in estimates.values()):
                raise ValueError('invalid diagnostic')
            observations[key] = {k: float(abs(value - t) / scale) for k, value in estimates.items()}
        if len(observations) != expected:
            raise ValueError(f'{version}: expected {expected} feedback cases, got {len(observations)}')
        methods = sorted(next(iter(observations.values())))
        data = np.array([[vals[k] for k in methods] for vals in observations.values()])
        ok = data <= threshold
        logs = np.log10(np.clip(data, 1e-15 if family == 'blackbox-cubature' else 1e-12, 1))
        report = dict(n=len(data), passed=dict(zip(methods, ok.sum(axis=0).tolist())),
                      all_pass=int(ok.all(axis=1).sum()), none_pass=int((~ok.any(axis=1)).sum()),
                      mean_log10_error=dict(zip(methods, logs.mean(axis=0).tolist())))
        if coupled:
            version += '-coupled'
            result['screen_pass'] = improved(report, result['pools'].values())
            print(family, 'screen pass:', result['screen_pass'], flush=True)
        result['pools'][version] = {**report, 'relative_errors': observations}
        print(family, version, 'threshold', threshold, json.dumps(report), flush=True)
    (root / 'comparison-screen.json').write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')
    if coupled and family == 'continuum-estimation' and result['screen_pass']:
        confirm_limit(root, observations, threshold)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('families', nargs='+', choices=STUDIES)
    parser.add_argument('--coupled', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('LEASE_CPUSET'):
        parser.error('run with scripts/ops/with_lease.py --pin')
    for name in args.families:
        check(name, coupled=args.coupled)
