"""galaxy-gravity r5 exploration: the r3 Cartesian FMM (unrolled kernels, no kernel splitting) at fixed (p, theta) on the
21 public snapshots (16 feedback + 5 samples). Per run: CPU (user + sys of the solve process, as the grader counts it),
peak RSS, RMS relative error, and the solver's interaction counts (FMM_VERBOSE). Run under with_lease.py --pin.

Usage: explore.py build | grid
"""
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path('/data/workspace/FrontierAM')
SRC = ROOT / 'tasks/galaxy-gravity/references/r3/source'
CASES = ROOT / 'tasks/galaxy-gravity/versions/v4/data/public/cases'
LIMITS = json.loads((ROOT / 'tasks/galaxy-gravity/versions/v4/data/public/local-limits.json').read_text())['limits']
WORK = Path('/tmp/fmm-r5')
OUT = WORK / 'explore.jsonl'
ORDERS = (6, 8, 10, 12)
THETAS = (0.35, 0.45, 0.55)


def snapshots() -> list[tuple[str, Path, Path, float]]:
    samples = WORK / 'samples'
    if not samples.exists():
        with tarfile.open(ROOT / '.runtime-ops/galaxy-gravity-v4/public.tar') as tar:
            members = [m for m in tar.getmembers() if m.name.startswith('samples/data/dev-')]
            tar.extractall(WORK, members=members, filter='data')
        (WORK / 'samples/data').rename(WORK / 'samples-data')
        (WORK / 'samples').rmdir()
        (WORK / 'samples-data').rename(samples)
    rows = [(name, CASES / f'{name}.in', CASES / f'{name}.ref', limit) for name, limit in LIMITS.items()]
    small = min(v for k, v in LIMITS.items() if k.startswith('fb-65536-'))
    rows += [(p.stem, p, p.with_suffix('.ref'), small) for p in sorted(samples.glob('dev-*.in'))]
    size = lambda r: r[1].stat().st_size
    return sorted(rows, key=lambda r: (size(r), r[0]))


def build() -> None:
    build_dir = WORK / 'build'
    build_dir.mkdir(parents=True, exist_ok=True)
    for f in ('solve.cpp', 'fmm_kernels.hpp', 'fmm_unrolled.hpp', 'fmm_harmonic.hpp', 'gen_unrolled.py'):
        (build_dir / f).write_bytes((SRC / f).read_bytes())
    subprocess.run(['g++', '-O3', '-std=c++17', '-march=x86-64-v3', '-funroll-loops', '-fno-math-errno',
                    '-fno-trapping-math', 'solve.cpp', '-o', 'solve'], cwd=build_dir, check=True)
    print('built', build_dir / 'solve')


def error(pred: Path, truth: Path) -> float:
    a = np.fromfile(pred, dtype='<f8').reshape(-1, 3)
    b = np.fromfile(truth, dtype='<f8').reshape(-1, 3)
    if not np.all(np.isfinite(a)):
        return float('inf')
    r = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return float(np.sqrt(np.mean(r * r)))


def run(env_extra: dict, name: str, inp: Path, ref: Path, limit: float, tag: str) -> dict:
    cpu = os.environ.get('LEASE_CPUSET', '0').replace('-', ',').split(',')[0]
    pred = WORK / f'pred-{os.getpid()}.bin'
    env = {'PATH': '/usr/bin:/bin', 'FMM_VERBOSE': '1', 'GALAXY_CPU_LIMIT_S': f'{limit:.6f}', **env_extra}
    start = time.monotonic()
    proc = subprocess.Popen(['taskset', '-c', cpu, str(WORK / 'build/solve'), str(inp), str(pred)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True)
    killed = False
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() - start > 2 * limit + 5:
            os.killpg(proc.pid, signal.SIGKILL)
            killed = True
        time.sleep(0.02)
    stderr = proc.stderr.read()
    row = {'tag': tag, 'case': name, 'limit_s': limit, **{k.lower(): v for k, v in env_extra.items()},
           'cpu_s': round(usage.ru_utime + usage.ru_stime, 4), 'rss_mib': round(usage.ru_maxrss / 1024, 1),
           'wall_s': round(time.monotonic() - start, 3), 'ok': (not killed) and os.waitstatus_to_exitcode(status) == 0}
    m = re.search(r'FMM P=(\d+) theta=([\d.]+) mac=\d+ ncells=(\d+) M2L=(\d+) P2P_CC=(\d+) P2P_CS=(\d+) P2P_pairs=(\d+)', stderr)
    if m:
        row.update(p=int(m[1]), theta=float(m[2]), ncells=int(m[3]), m2l=int(m[4]), p2p_cc=int(m[5]), p2p_cs=int(m[6]),
                   p2p_pairs=int(m[7]))
    if row['ok']:
        row['error'] = error(pred, ref)
    pred.unlink(missing_ok=True)
    row['cpu_frac'] = round(row['cpu_s'] / limit, 3)
    with OUT.open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    if sys.argv[1] == 'build':
        build()
    elif sys.argv[1] == 'grid':
        rows = snapshots()
        for p in ORDERS:
            for theta in THETAS:
                env = {'FMM_UNROLLED': '1', 'FMM_ORDER': str(p), 'FMM_THETA': str(theta), 'FMM_MAC': '0',
                       'FMM_NCRIT': '96', 'FMM_NCC_POST': '96', 'FMM_NCS': '256'}
                for name, inp, ref, limit in rows:
                    run(env, name, inp, ref, limit, 'grid')
    elif sys.argv[1] == 'thresholds':
        rows = snapshots()
        for ncrit, ncc, ncs in ((64, 64, 192), (128, 128, 320)):
            for p in (8, 10):
                for theta in (0.45, 0.55):
                    env = {'FMM_UNROLLED': '1', 'FMM_ORDER': str(p), 'FMM_THETA': str(theta), 'FMM_MAC': '0',
                           'FMM_NCRIT': str(ncrit), 'FMM_NCC_POST': str(ncc), 'FMM_NCS': str(ncs)}
                    for name, inp, ref, limit in rows:
                        run(env, name, inp, ref, limit, 'thresholds')


if __name__ == '__main__':
    main()
