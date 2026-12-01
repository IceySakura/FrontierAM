#!/usr/bin/env python3
"""Prepare and seal a model-based version of polarization-demosaicking (v4-v6: tasks/polarization-demosaicking/versions/<v>/).

  draw     secret seeds of the private (150) and held-out feedback (30) scenes and public seeds of the 10 samples
           -> data/private/seeds.json
  bounds   each scene's lower bound (grader/bound.py) inside the task image, which is the NumPy the grader regenerates
           scenes with, on WORKERS development leases in parallel -> var/raw/polarization-<v>/bounds-*.json
  merge    scene files named by their region (v4) or material (v5, v6) count (single__ / multi__; few__ / many__ with
           at most / more than 4 materials in v5, 6 in v6): data/private/scenes.json (scored),
           data/public/scenes.json (held-out feedback; both internal only), workspace/samples.json (public)
  seal     .runtime-ops/polarization-demosaicking-<v>/: lock.json (image, workspace and data hashes) and public.tar
           (workspace/, the model-visible files)

Usage: prepare_polarization_v4.py draw|bounds|merge|seal [--version v4|v5|v6] [--workers W] [--memory-gib M] [--kind dev|grade]
       [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = WORKSPACE = SEEDS = SCORED = FEEDBACK = SAMPLES = WORK = SEALED = Path()


def use(version: str) -> None:
    global VERSION, WORKSPACE, SEEDS, SCORED, FEEDBACK, SAMPLES, WORK, SEALED
    VERSION = ROOT / 'tasks/polarization-demosaicking/versions' / version
    WORKSPACE = VERSION / 'workspace'
    SEEDS = VERSION / 'data/private/seeds.json'
    SCORED = VERSION / 'data/private/scenes.json'
    FEEDBACK = VERSION / 'data/public/scenes.json'
    SAMPLES = WORKSPACE / 'samples.json'
    WORK = ROOT / f'var/raw/polarization-{version}'
    SEALED = ROOT / f'.runtime-ops/polarization-demosaicking-{version}'


COUNTS = {'private': 150, 'feedback': 30, 'samples': 10}


def spec() -> dict:
    return json.loads((VERSION / 'task.json').read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(target: Path) -> Path:
    """grader/*.py with the public generator beside them: what runs inside the container."""
    target.mkdir(parents=True, exist_ok=True)
    for path in (VERSION / 'grader').glob('*.py'):
        shutil.copy2(path, target / path.name)
    shutil.copy2(WORKSPACE / 'generator.py', target / 'generator.py')
    return target


def draw(force: bool) -> None:
    if SEEDS.exists() and not force:
        raise SystemExit(f'{SEEDS} exists (--force draws new seeds)')
    SEEDS.parent.mkdir(parents=True, exist_ok=True)
    # 128-bit seeds: a submission sees a private mosaic for at most 60 s of CPU, far from any seed search
    seeds = {part: [secrets.randbits(128) for _ in range(count)] for part, count in COUNTS.items()}
    SEEDS.write_text(json.dumps(seeds, indent=1) + '\n')
    print(json.dumps({part: len(v) for part, v in seeds.items()}))


def bounds(workers: int, memory_gib: int, kind: str) -> None:
    """Every part split into `workers` chunks; each chunk in its own container on its own development lease."""
    seeds = json.loads(SEEDS.read_text())
    image = spec()['images']['task']['tag']
    WORK.mkdir(parents=True, exist_ok=True)
    code = bundle(Path(tempfile.mkdtemp(prefix=f'pol-{VERSION.name}-bundle-')))
    jobs = []
    for part, values in seeds.items():
        items = [{'id': f'{part}-{i:03d}', 'seed': s} for i, s in enumerate(values)]
        for k in range(workers):
            chunk = items[k::workers]
            if chunk:
                (WORK / f'in-{part}-{k}.json').write_text(json.dumps(chunk) + '\n')
                jobs.append(f'{part}-{k}')

    def run(job: str) -> str:
        if (WORK / f'bounds-{job}.json').exists():
            return f'{job}: kept'
        command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '$LEASE_CPUSET',
                   '--cgroup-parent', '$LEASE_CGROUP', '--memory', f'{memory_gib * 1024 - 512}m', '-v', f'{code}:/v4:ro',
                   '-v', f'{WORK}:/out',
                   '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
                   image, 'python3', '/v4/compute_bounds.py', f'/out/in-{job}.json', f'/out/bounds-{job}.json']
        shell = ' '.join(c if c.startswith('$') else f"'{c}'" for c in command)
        done = subprocess.run([str(ROOT / 'nexus/.venv/bin/python'), str(ROOT / 'scripts/ops/with_lease.py'), '--kind', kind,
                               '--pin', '--memory-gib', str(memory_gib), '--isolation', 'shared', '--', 'bash', '-c', shell],
                              cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT)}, capture_output=True, text=True)
        (WORK / f'bounds-{job}.log').write_text(done.stdout + done.stderr)
        return f'{job}: exit {done.returncode}'

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)


def category(count: int) -> str:
    if VERSION.name == 'v4':
        return 'single' if count == 1 else 'multi'
    return 'few' if count <= (4 if VERSION.name == 'v5' else 6) else 'many'


def merge() -> None:
    def load(part: str) -> list[dict]:
        rows = [r for path in sorted(WORK.glob(f'bounds-{part}-*.json')) for r in json.loads(path.read_text())]
        if len(rows) != COUNTS[part]:
            raise SystemExit(f'{part}: {len(rows)} of {COUNTS[part]} bounds')
        rows.sort(key=lambda r: r['id'])
        prefix = {'private': 'p', 'feedback': 'f', 'samples': 's'}[part]
        count = 'regions' if VERSION.name == 'v4' else 'materials'
        return [{'id': f'{category(r["regions"])}__{prefix}{i:03d}', 'seed': r['seed'],
                 'bound_mse': r['bound_mse'], 'truth_sha256': r['truth_sha256'], count: r['regions'],
                 'sigma_n': r['sigma_n']} for i, r in enumerate(rows)]
    SCORED.write_text(json.dumps(load('private'), indent=1) + '\n')
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    FEEDBACK.write_text(json.dumps(load('feedback'), indent=1) + '\n')
    SAMPLES.write_text(json.dumps(load('samples'), indent=1) + '\n')
    print(json.dumps({'scored': COUNTS['private'], 'feedback': COUNTS['feedback'], 'samples': COUNTS['samples']}))


def seal(force: bool) -> None:
    if (SEALED / 'lock.json').exists() and not force:
        raise SystemExit(f'{SEALED} is sealed (--force reseals)')
    task = spec()
    image = task['images']['task']['tag']
    image_id = subprocess.run(['docker', 'image', 'inspect', image, '--format', '{{.Id}}'], capture_output=True,
                              text=True, check=True).stdout.strip()
    SEALED.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(WORKSPACE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                info = tar.gettarinfo(str(path), arcname=str(path.relative_to(WORKSPACE)))
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mtime = 0
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
    (SEALED / 'public.tar').write_bytes(buffer.getvalue())
    data = {'scored': SCORED, 'feedback': FEEDBACK, 'samples': SAMPLES}
    lock = {'name': task['name'], 'status': task['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'),
            'image': {'tag': image, 'id': image_id, 'replaces': []},
            'public_tar_sha256': sha(SEALED / 'public.tar'),
            'grader_sha256': {p.name: sha(p) for p in sorted((VERSION / 'grader').glob('*.py'))},
            'data': {k: str(p.relative_to(ROOT)) for k, p in data.items()},
            'data_sha256': {k: sha(p) for k, p in data.items()}, 'roots': {}, 'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'image': image_id[:19], 'public_tar': lock['public_tar_sha256'][:12]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('draw', 'bounds', 'merge', 'seal'))
    parser.add_argument('--version', default='v4', choices=('v4', 'v5', 'v6'))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--memory-gib', type=int, default=5, help='lease reservation of each bounds worker')
    parser.add_argument('--kind', default='dev', choices=('dev', 'grade'), help='slot kind the bounds workers lease')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    use(args.version)
    {'draw': lambda: draw(args.force), 'bounds': lambda: bounds(args.workers, args.memory_gib, args.kind), 'merge': merge,
     'seal': lambda: seal(args.force)}[args.command]()


if __name__ == '__main__':
    main()
