"""Public cold starts only. Freeze on samples; feedback is an exclusive one-shot."""
import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from assemble import HERE, PUBLIC, WORK, candidate, check_lease, control, digest
from screen import paired

LIMIT = 1.25
NAMES = ('rl20', 'r4fast', 'r5')


def read_array(output):
    with output.open('rb') as stream:
        x = np.load(stream, allow_pickle=False)
        if stream.read(1):
            raise ValueError('Trailing bytes')
    if (x.shape != (32, 32, 32) or x.dtype not in (np.float32, np.float64)
            or not np.isfinite(x).all() or x.min() < 0.):
        raise ValueError('Invalid intensity volume')
    return x.astype('d')


def cold(src, obs, output):
    env = dict(os.environ, SEED='1', TIME_BUDGET_SECONDS=str(LIMIT))
    cmd = [sys.executable, '-I', '-B', 'solution.py', str(obs), str(output)]
    t0 = time.monotonic()
    env['DECONV_DEADLINE_MONOTONIC'] = str(t0 + LIMIT)
    try:
        proc = subprocess.run(cmd, cwd=src, env=env, capture_output=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return {'wall_s': time.monotonic() - t0, 'failure': 'timeout'}, None
    elapsed = time.monotonic() - t0
    record = {'wall_s': elapsed}
    if proc.returncode or elapsed > LIMIT:
        record['failure'] = f'exit {proc.returncode}' if proc.returncode else 'deadline'
        return record, None
    try:
        x = read_array(output)
    except (OSError, ValueError, EOFError) as exc:
        record['failure'] = str(exc)
        return record, None
    return record, x


def score(e, u, w):
    if e is None:
        return 0.
    if u is None or w is None or not u > w > 0:
        return None
    if e >= u:
        return 0.
    return 50 * (u - e) / (u - w) if e >= w else 100 - 50 * e / w


def summarize(rows):
    summary, es = {}, {}
    for name in NAMES:
        runs = [r[name] for r in rows]
        times = sorted(r['wall_s'] for r in runs)
        failed = sum('failure' in r for r in runs)
        if not failed:
            es[name] = [min(1., r['nmse']) for r in runs]
        summary[name] = dict(
            n=len(runs), failures=failed,
            uncapped=None if failed else statistics.mean(r['nmse'] for r in runs),
            E=None if failed else statistics.mean(es[name]),
            mean_s=statistics.mean(times), median_s=statistics.median(times),
            p95_s=times[math.ceil(.95 * len(times)) - 1], max_s=times[-1],
            over_1s=sum(t > 1. for t in times), over_1_25s=sum(t > LIMIT for t in times))
    u, w = summary['rl20']['E'], summary['r4fast']['E']
    for name in NAMES:
        summary[name]['score_100'] = score(summary[name]['E'], u, w)
    if 'r5' in es and 'r4fast' in es:
        summary['r5_vs_r4fast'] = paired(es['r5'], es['r4fast'])
    return summary


def one_case(paths, row, index, root, tmp):
    n = index % len(NAMES)
    order = NAMES[n:] + NAMES[:n]
    record = dict(case=row['case'], order=order)
    predictions = {}
    for name in order:
        record[name], predictions[name] = cold(
            paths[name], root / row['observed'], tmp / f'{name}-{index}.npy')
    clean = np.load(root / row['truth'], allow_pickle=False).astype('d')
    denom = max(float((clean ** 2).mean()), 1e-12)
    for name, pred in predictions.items():
        if pred is not None:
            record[name]['nmse'] = float(((pred - clean) ** 2).mean()) / denom
    return record


def prepare(cfg):
    weak = WORK / 'rl20'
    weak.mkdir(exist_ok=True)
    shutil.copyfile(HERE / 'rl20.py', weak / 'solution.py')
    fast = control(build=True)
    trial = candidate(fast, cfg, WORK / 'eval-r5', build=True)
    paths = {'rl20': weak, 'r4fast': fast, 'r5': trial}
    frozen = dict(config=cfg, sha256=digest(trial), r4fast_sha256=digest(fast),
                  rl20_sha256=digest(weak))
    return paths, frozen


def main(split, views):
    check_lease()
    if split == 'feedback':
        frozen = json.loads((HERE / 'frozen.json').read_text())
        if json.loads((WORK / 'freeze.json').read_text()) != frozen:
            raise RuntimeError('Run the sample freeze first')
        paths, rebuilt = prepare(frozen['config'])
        if rebuilt != frozen or digest(WORK / 'source') != frozen['sha256']:
            raise RuntimeError('A source package changed after the sample freeze')
        tag, expected = 'feedback', 96
    else:
        post = json.loads((WORK / f'finalist-{views}.json').read_text())
        for fewer in range(2, views):
            short = json.loads((WORK / f'finalist-{fewer}.json').read_text())
            comparison = paired(post['errors'], short['errors'])
            print(f'Screening {views} vs {fewer} views:', comparison, flush=True)
            if comparison['delta'] >= -1e-4 or comparison['worst_loo'] >= 0.:
                raise RuntimeError(f'Use the simpler {fewer}-view candidate')
        paths, frozen = prepare(post['config'])
        tag, expected = f'samples-{views}', 32
    rows = []
    with (WORK / f'{tag}.jsonl').open('x') as log, tempfile.TemporaryDirectory(dir=WORK) as tmp:
        root = PUBLIC / split
        cases = json.loads((root / 'manifest.json').read_text())['cases']
        assert len(cases) == expected
        for i, row in enumerate(cases):
            result = one_case(paths, row, i, root, Path(tmp))
            print(json.dumps(result), file=log, flush=True)
            rows.append(result)
            if (i + 1) % 16 == 0:
                print(f'{split}: {i + 1}/{expected} cold triplets', flush=True)
    report = dict(split=split, calibration=False, python=sys.version.split()[0], numpy=np.__version__,
                  cpuset=os.environ['LEASE_CPUSET'], freeze=frozen,
                  metric='E=mean min(1,nMSE); U=independent RL20, W=original r4-fast',
                  mapping='0 if failed or E>=U; 50*(U-E)/(U-W) if E>=W; else 100-50*E/W',
                  stats=summarize(rows))
    out = json.dumps(report, indent=2) + '\n'
    (WORK / f'{tag}.json').write_text(out)
    print(out, flush=True)
    stats = report['stats']
    if split == 'samples' and not any(stats[name]['failures'] for name in NAMES):
        if abs(stats['r5']['E'] - post['stats']['E']) > 1e-6:
            raise RuntimeError('Cold calculation differs from the screened variant')
        if (stats['r5']['max_s'] <= 1. and
                stats['r5']['E'] < stats['r4fast']['E'] < stats['rl20']['E']):
            # Keep a source-only package separate from the compiled timing copy.
            src = candidate(paths['r4fast'], frozen['config'], WORK / 'source')
            assert digest(src) == frozen['sha256']
            with (WORK / 'freeze.json').open('x') as f:
                print(json.dumps(frozen, indent=2), file=f)
            print('Frozen:', src)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['samples', 'feedback'])
    parser.add_argument('--views', type=int, choices=(2, 3, 4))
    args = parser.parse_args()
    if (args.split == 'samples') != (args.views is not None):
        parser.error('--views is required on samples and forbidden on feedback')
    main(args.split, args.views)
