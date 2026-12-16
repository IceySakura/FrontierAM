"""Paired serial cold starts on the specified public v3 cases only, under a dev lease."""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from assemble import R4, ROOT, SELECTED, WORK, assemble

PUBLIC = ROOT / 'var/raw/experiment-variants/fluorescence-deconvolution-v3'


def cold_start(source, case, output):
    env = dict(os.environ, SEED='1', TIME_BUDGET_SECONDS='1.25')
    cmd = [sys.executable, '-I', '-B', 'solution.py', str(case), str(output)]
    start = time.monotonic()
    env['DECONV_DEADLINE_MONOTONIC'] = str(start + 1.25)
    subprocess.run(cmd, cwd=source, env=env, check=True)
    wall = time.monotonic() - start
    return wall, np.load(output, allow_pickle=False)


def rms(x):
    return math.sqrt(float(np.mean(x * x)))


def evaluate(sources, split, index, tmp):
    stem = f'case_{index:03d}'
    folder = PUBLIC / split / 'cases'
    names = list(sources)
    runs = {}
    for name in names[::-1] if index % 2 else names:
        runs[name] = cold_start(sources[name], folder / f'{stem}.npz', tmp / f'{split}-{stem}-{name}.npy')

    truth = np.load(folder / f'{stem}_truth.npy', allow_pickle=False).astype(np.float64)
    denom = max(float(np.mean(truth * truth)), 1e-12)
    control = runs['r4'][1].astype(np.float64)
    row = {'split': split, 'case': stem}
    for name in names:
        wall, pred = runs[name]
        if (pred.shape != truth.shape or pred.dtype != np.float32
                or not np.isfinite(pred).all() or np.any(pred < 0)):
            raise ValueError(f'Invalid output: {split}/{stem} {name}')
        pred64 = pred.astype(np.float64)
        e = float(np.mean((pred64 - truth) ** 2)) / denom
        row[name] = {'wall_s': wall, 'nmse': e, 'exact': np.array_equal(pred64, control),
                     'rel_rms': rms(pred64 - control) / max(rms(control), 1e-6)}
    return row


def summarize(rows, name):
    runs = [r[name] for r in rows]
    errors = [r['nmse'] for r in runs]
    times = sorted(r['wall_s'] for r in runs)
    return {
        'n': len(rows), 'nmse': statistics.mean(errors),
        'capped': statistics.mean(min(1., e) for e in errors),
        'exact': sum(r['exact'] for r in runs),
        'max_rel_rms': max(r['rel_rms'] for r in runs),
        'max_abs_delta_nmse': max(abs(r[name]['nmse'] - r['r4']['nmse']) for r in rows),
        'mean_s': statistics.mean(times), 'median_s': statistics.median(times),
        'p95_s': times[math.ceil(0.95 * len(times)) - 1], 'max_s': times[-1],
        'over_1s': sum(t > 1.0 for t in times), 'over_1.25s': sum(t > 1.25 for t in times),
    }


def equivalent(summary, name):
    a, b = summary['r4'], summary[name]
    return (abs(a['nmse'] - b['nmse']) <= 1e-7 and abs(a['capped'] - b['capped']) <= 1e-7
            and b['max_abs_delta_nmse'] <= 5e-6 and b['max_rel_rms'] <= 1e-5)


def main(compare_kernels):
    backends = ['blocked', 'direct'] if compare_kernels else [SELECTED]
    splits = {'samples': 4} if compare_kernels else {'samples': 32, 'feedback': 96}
    sources = {'r4': R4}
    for backend in backends:
        sources[backend] = assemble(backend, trial=True, build=True)
    tag = 'kernels' if compare_kernels else 'public'
    rows = []
    with tempfile.TemporaryDirectory(dir=WORK) as tmp, (WORK / f'{tag}.jsonl').open('w') as log:
        for split, count in splits.items():
            for i in range(count):
                row = evaluate(sources, split, i, Path(tmp))
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                if (i + 1) % 16 == 0:
                    print(f'{split}: {i + 1}/{count}', flush=True)
    stats = {}
    for split in [*splits, 'pooled']:
        subset = [r for r in rows if split == 'pooled' or r['split'] == split]
        stats[split] = {name: summarize(subset, name) for name in sources}
    pooled = stats['pooled']
    eligible = [k for k in backends if all(equivalent(group, k) for group in stats.values())]
    if compare_kernels:
        best = min((pooled[k]['median_s'] for k in eligible), default=math.inf)
        close = [k for k in eligible if pooled[k]['median_s'] <= 1.05 * best]
        choice = max(close, key=lambda k: (pooled[k]['exact'], k == 'blocked'), default='r4')
    else:
        ok = (SELECTED in eligible and pooled[SELECTED]['max_s'] <= 1.0 and
              all(pooled[SELECTED][key] < pooled['r4'][key] for key in ('mean_s', 'p95_s')))
        choice = SELECTED if ok else 'r4'
    report = json.dumps({'stats': stats, 'equivalent': eligible, 'choice': choice}, indent=2)
    (WORK / f'{tag}.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-kernels', action='store_true', help='first four samples only')
    main(parser.parse_args().compare_kernels)
