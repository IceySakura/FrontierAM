"""Select the trajectory-covariance v2 r2 strong reference on the public data.

The rules were fixed before any run in tasks/trajectory-covariance/references/r2/SELECTION.md: the 40 configurations of
the VAR family, the 150 public inputs, the verifier's loss (per case ||S^-1/2 (H - S) S^-1/2||_F, sqrt(d) for a
failure, mean per (model, length) cell, then the mean over the 30 cells), lowest L wins and the chosen configuration
must stay within 0.8 x 5 s per case. The private set is not touched here.

Usage: FRONTIERAM_RUNTIME=$PWD/.runtime-recal .venv-ops/bin/python scripts/references/traj-r2-select.py run OUT [--workers N] [--configs a,b]
       traj-r2-select.py score OUT
"""

import argparse
import collections
import itertools
import json
import math
import os
import subprocess
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tasks/trajectory-covariance/references/r2/var'))
DATA = ROOT / 'tasks/trajectory-covariance/versions/v2/data/public'
ORDERS = ('fixed1', 'aic', 'aicc', 'bic', 'hq')
LIMIT = 4.0   # 0.8 x the 5 s per-case limit (results/EVAL_TIME_LIMITS.md)


def configs() -> dict[str, dict]:
    out = {}
    for order, bias, dof, project in itertools.product(ORDERS, (False, True), (False, True), (False, True)):
        name = f"{order}{'-pope' if bias else ''}{'-dof' if dof else ''}{'-psd' if project else ''}"
        out[name] = {'order': order, 'bias': bias, 'dof': dof, 'project': project}
    return out


def loss(h: np.ndarray, s: np.ndarray) -> float:
    w, v = np.linalg.eigh(s)
    root = v @ np.diag(w ** -0.5) @ v.T
    return float(np.linalg.norm(root @ (h - s) @ root))


def one(job: tuple[str, dict, dict]) -> tuple[str, str, float | None, float]:
    from var_family import estimate
    name, config, case = job
    x = np.load(DATA / case['input'], allow_pickle=False)
    started = time.monotonic()
    try:
        h = estimate(x, **config)
        seconds = time.monotonic() - started
        if h.shape != (case['d'], case['d']) or not np.isfinite(h).all():
            return name, case['id'], None, seconds
        value = loss(h, np.load(DATA / case['reference'], allow_pickle=False))
    except (np.linalg.LinAlgError, ValueError, MemoryError):
        return name, case['id'], None, time.monotonic() - started
    return name, case['id'], (value if math.isfinite(value) else None), seconds


def shard(names, slot):
    from arena.cli import context
    _, broker, _ = context()
    if not any(r['slot'] == slot and r['owner'] == 'trajectory r2 public grid' for r in broker.leases()):
        raise RuntimeError('missing public sweep lease')
    cases = json.loads((DATA / 'manifest.json').read_text())['cases']
    grid = configs()
    rows = {}
    for name in names:
        for case in cases:
            _, case_id, value, seconds = one((name, grid[name], case))
            rows.setdefault(name, {})[case_id] = {'loss': value, 'seconds': seconds}
    return rows


def run(args) -> None:
    from arena.cli import context
    _, broker, _ = context()
    chosen = configs()
    if args.configs:
        chosen = {k: chosen[k] for k in args.configs.split(',')}
    workers = min(len(chosen), args.workers)
    if workers < 1:
        raise ValueError('positive worker count required')
    args.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONDONTWRITEBYTECODE': '1',
           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}

    def leased(names):
        with broker.acquire('dev', 2 * 2**30, 'trajectory r2 public grid') as lease:
            out = args.out.resolve() / f'{lease.id}-{names[0]}.json'
            subprocess.run(['systemd-run', '--scope', '--quiet', '--collect', f'--slice={lease.cgroup_parent}',
                            '-p', f'AllowedCPUs={lease.cpuset}', '-p', 'MemoryMax=2G', '--', 'nice', '-n', '19',
                            sys.executable, __file__, 'shard', str(out), lease.id, *names],
                           check=True, cwd=ROOT, env=env, pass_fds=lease.fds)
            return json.loads(out.read_text())

    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(leased, [list(chosen)[i::workers] for i in range(workers)]):
            rows.update(result)
    if set(rows) != set(chosen):
        raise ValueError('incomplete grid')
    (args.out / 'raw.json').write_text(json.dumps(rows, indent=1) + '\n')
    score(args)


def score(args) -> None:
    cases = json.loads((DATA / 'manifest.json').read_text())['cases']
    rows = json.loads((args.out / 'raw.json').read_text())
    results = {}
    for name, per_case in rows.items():
        if len(cases) != 150 or set(per_case) != {case['id'] for case in cases}:
            raise ValueError(f'{name}: incomplete public measurement')
        cells, failures, slowest = collections.defaultdict(list), 0, 0.0
        for case in cases:
            record = per_case.get(case['id']) or {}
            value = record.get('loss')
            slowest = max(slowest, record.get('seconds') or 0.0)
            if value is None:
                failures += 1
                value = math.sqrt(case['d'])
            cells[(case['model'], case['length'])].append(value)
        means = [sum(v) / len(v) for v in cells.values()]
        results[name] = {'L': sum(means) / len(means), 'failures': failures, 'slowest_seconds': slowest,
                         'within_margin': slowest <= LIMIT}
    (args.out / 'scores.json').write_text(json.dumps(results, indent=1) + '\n')
    for name, r in sorted(results.items(), key=lambda kv: kv[1]['L']):
        flag = '' if r['within_margin'] else '  超余量'
        print(f"{name:24s} L = {r['L']:.6f}  失败 {r['failures']:3d}  最长 {r['slowest_seconds']:5.2f}s{flag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('out', type=Path)
    r.add_argument('--workers', type=int, default=1)
    r.add_argument('--configs')
    s = sub.add_parser('score')
    s.add_argument('out', type=Path)
    w = sub.add_parser('shard')
    w.add_argument('out', type=Path)
    w.add_argument('slot')
    w.add_argument('names', nargs='+')
    args = parser.parse_args()
    if args.command == 'shard':
        args.out.write_text(json.dumps(shard(args.names, args.slot)) + '\n')
    elif args.command == 'run':
        run(args)
    else:
        score(args)


if __name__ == '__main__':
    main()
