#!/usr/bin/env python3
"""Replay the r5 protocol probe on all 48 public cases at each internal target."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'r5'))
from calibrate_queries import TASK, load_oracle, run_once  # noqa: E402


def trial(args):
    mult, spec = args
    n = spec['n']
    gap, used, exact = run_once(HERE.parent / 'r5/strong', spec, int(mult * n), load_oracle(spec))
    return {'id': spec['id'], 'family': spec['family'], 'regime': spec['regime'],
            'gap': gap, 'queries': used, 'exact': exact, 'error': used / (64 * n) if exact else 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', required=True, help='comma-separated multiples of n')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--screen', nargs='+', default=[],
                        help='public case IDs to check before running the remaining cases')
    args = parser.parse_args()
    specs = json.loads((TASK / 'versions/v4/data/public/instances.json').read_text())['instances']
    first = [spec for spec in specs if spec['id'] in args.screen]
    if len(first) != len(set(args.screen)):
        parser.error('unknown public case ID in --screen')
    rest = [spec for spec in specs if spec['id'] not in args.screen]
    with ProcessPoolExecutor(args.workers) as pool:
        for value in args.targets.split(','):
            mult = Fraction(value)
            rows = list(pool.map(trial, ((mult, spec) for spec in first)))
            if any(not row['exact'] for row in rows):
                print(json.dumps({'target_n': str(mult), 'screen_failed':
                                  {row['id']: row['gap'] for row in rows if not row['exact']}}), flush=True)
                continue
            rows += pool.map(trial, ((mult, spec) for spec in rest))
            cells = {}
            for row in rows:
                cells.setdefault(row['family'], {}).setdefault(row['regime'], []).append(row['error'])
            means = [sum(sum(v) / len(v) for v in reg.values()) / len(reg) for reg in cells.values()]
            misses = [r for r in rows if not r['exact']]
            print(json.dumps({'target_n': str(mult), 'exact': len(rows) - len(misses),
                              'cases': len(rows), 'raw_error': sum(means) / len(means),
                              'misses': {r['id']: r['gap'] for r in misses}}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
