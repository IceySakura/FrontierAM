#!/usr/bin/env python3
"""Run lab.py on development leases, one container of the task image per chunk of seeds.

Usage: run_lab.py VERSION TAG --seeds A-B [--workers W] [--solution NAME=DIR ...]
VERSION is a directory under tasks/polarization-demosaicking/versions/ (its grader/*.py and workspace/generator.py are
the scene model under test); results go to var/raw/polarization-lab/TAG-*.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = ROOT / 'tasks/polarization-demosaicking'
IMAGE = 'frontieram-polarization-demosaicking:amd64-vnext-1.3.0-dev'
OUT = ROOT / 'var/raw/polarization-lab'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('version')
    parser.add_argument('tag')
    parser.add_argument('--seeds', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--memory-gib', type=int, default=4, help='lease reservation; the container gets 0.5 GiB less')
    parser.add_argument('--kind', default='dev', choices=('dev', 'grade'), help='slot kind to lease')
    parser.add_argument('--solution', action='append', default=[])
    args = parser.parse_args()
    low, high = (int(x) for x in args.seeds.split('-'))
    seeds = list(range(low, high + 1))
    bundle = Path(tempfile.mkdtemp(prefix='pol-lab-'))
    for path in (TASK / 'versions' / args.version / 'grader').glob('*.py'):
        shutil.copy2(path, bundle / path.name)
    shutil.copy2(TASK / 'versions' / args.version / 'workspace/generator.py', bundle / 'generator.py')
    shutil.copy2(Path(__file__).with_name('lab.py'), bundle / 'lab.py')
    os.chmod(bundle, 0o755)
    OUT.mkdir(parents=True, exist_ok=True)
    mounts, names = [], []
    for i, item in enumerate(args.solution):
        name, path = item.split('=', 1)
        mounts += ['-v', f'{Path(path).resolve()}:/sol/{i}:ro']
        names += ['--solution', f'{name}=/sol/{i}']

    def run(k: int) -> str:
        chunk = [str(s) for s in seeds[k::args.workers]]
        if not chunk:
            return f'{k}: empty'
        command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '$LEASE_CPUSET',
                   '--cgroup-parent', '$LEASE_CGROUP', '--memory', f'{int((args.memory_gib - 0.5) * 1024)}m',
                   '-v', f'{bundle}:/lab:ro', '-v', f'{OUT}:/out',
                   *mounts, '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'OMP_NUM_THREADS=1',
                   '-e', 'OPENBLAS_NUM_THREADS=1', IMAGE, 'python3', '/lab/lab.py', '/lab', f'/out/{args.tag}-{k}.json',
                   *chunk, *names]
        shell = ' '.join(c if c.startswith('$') else f"'{c}'" for c in command)
        done = subprocess.run([str(ROOT / 'nexus/.venv/bin/python'), str(ROOT / 'scripts/ops/with_lease.py'), '--kind',
                               args.kind, '--pin', '--memory-gib', str(args.memory_gib), '--isolation', 'shared', '--',
                               'bash', '-c', shell],
                              cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT)}, capture_output=True, text=True)
        (OUT / f'{args.tag}-{k}.log').write_text(done.stdout + done.stderr)
        return f'{k}: exit {done.returncode}'

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(run, range(args.workers)):
            print(line, flush=True)
    rows = [r for k in range(args.workers) if (OUT / f'{args.tag}-{k}.json').exists()
            for r in json.loads((OUT / f'{args.tag}-{k}.json').read_text())]
    print(json.dumps(sorted(rows, key=lambda r: r['seed']), indent=1))


if __name__ == '__main__':
    main()
