"""Local candidate check for the per-family baselines (no sandbox): methods of family/solution.py run in-process against
the oracle of the samples and public instances, under the driver's budget, batch size and coordinate bound, and their
clipped log10 errors are compared with GPCA-RQMC on the same seeds (paired gain, clipped to [-2, 2]).

Usage (on a lease): with_lease.py --kind dev --pin -- python3 local_check.py [--methods gpca preint ds ceis]
    [--families H3 C1 ...] [--sets samples public] [--seeds 4] [--out rows.json]
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path.insert(0, str(TASK / 'versions/v3/generation'))
sys.path.insert(0, str(HERE / 'family'))
import oracle  # noqa: E402
import solution  # noqa: E402

BUDGET, MAX_BATCH, BOUND, CLIP = 2 ** 14, 4096, 40.0, 2.0
COUNTED = ('H3', 'H3t', 'C1', 'C1t', 'C2', 'C3', 'C4', 'C5', 'C6', 'lv_call', 'lv_digital')


class FakeSession:
    def __init__(self, spec: dict, seed: int, family: str):
        self.f = oracle.make(spec)
        self.d, self.budget, self.max_batch, self.seed, self.used = int(spec['d']), BUDGET, MAX_BATCH, seed, 0
        self.init = {'type': 'init', 'dimension': self.d, 'budget': BUDGET, 'max_batch': MAX_BATCH, 'seed': seed,
                     'family': family}

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def query(self, points) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if points.shape[1] != self.d:
            raise ValueError('wrong dimension')
        if len(points) > self.remaining:
            raise ValueError(f'budget exceeded: {self.used} + {len(points)}')
        if not np.all(np.isfinite(points)) or np.any(np.abs(points) > BOUND):
            raise ValueError('point outside the domain')
        out = np.concatenate([self.f(points[i:i + MAX_BATCH]) for i in range(0, len(points), MAX_BATCH)])
        self.used += len(points)
        return out


def run(job: tuple) -> dict:
    instance, method, j = job
    seed = int(instance['seed']) + 7919 * j
    truth, floor = float(instance['reference']['value']), float(instance['reference']['e_floor'])
    row = {'id': instance['id'], 'family': instance['family'], 'd': instance['d'], 'method': method, 'rep': j}
    session = FakeSession(instance['spec'], seed, instance['family'])
    started = time.monotonic()
    try:
        estimate = solution.METHODS[method](session)
        raw = math.log10(max(abs(estimate - truth) / abs(truth), 1e-300))
        row.update(ok=True, raw=raw, e=min(0.0, max(floor, raw)), used=session.used)
    except Exception as exc:  # noqa: BLE001
        row.update(ok=False, error=f'{type(exc).__name__}: {exc}', used=session.used)
    row['seconds'] = time.monotonic() - started
    return row


def summary(rows: list[dict], methods: list[str]) -> None:
    by_key = {(r['id'], r['rep'], r['method']): r for r in rows}
    fams = sorted({r['family'] for r in rows}, key=lambda f: (f not in COUNTED, f))
    print(f'{"family":<12}' + ''.join(f'{m:>22}' for m in methods))
    for fam in fams:
        line = f'{fam:<12}'
        for m in methods:
            pairs, es, slow, bad = [], [], 0.0, 0
            for r in rows:
                if r['family'] != fam or r['method'] != m:
                    continue
                if not r['ok']:
                    bad += 1
                    continue
                es.append(r['e'])
                slow = max(slow, r['seconds'])
                ref = by_key.get((r['id'], r['rep'], 'gpca'))
                if ref and ref['ok']:
                    pairs.append(min(CLIP, max(-CLIP, ref['e'] - r['e'])))
            cellv = f'{np.mean(es):6.2f} g{np.mean(pairs):+5.2f} {slow:4.1f}s' if es else '   -'
            line += f'{cellv + (f" !{bad}" if bad else ""):>22}'
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', default=['gpca', 'preint', 'ds', 'ceis'])
    parser.add_argument('--families', nargs='+', default=list(COUNTED))
    parser.add_argument('--sets', nargs='+', default=['samples', 'public'])
    parser.add_argument('--seeds', type=int, default=4)
    parser.add_argument('--data', default=str(TASK / 'versions/v3.6/data'))
    parser.add_argument('--out')
    parser.add_argument('--jobs', type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    instances = [x for s in args.sets for x in json.load(open(Path(args.data) / s / 'instances.json'))['instances']
                 if x['family'] in args.families]
    methods = list(dict.fromkeys(['gpca', *args.methods]))
    jobs = [(x, m, j) for x in instances for m in methods for j in range(args.seeds)]
    print(f'{len(instances)} instances, {len(jobs)} runs on {args.jobs} cores', flush=True)
    with Pool(args.jobs) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        if not r['ok']:
            print('FAIL', r['id'], r['method'], r['error'])
    print('mean clipped e, paired gain over gpca (positive = better), slowest run')
    summary(rows, methods)


if __name__ == '__main__':
    main()
