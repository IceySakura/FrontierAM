"""galaxy-gravity r5 selection runs (tasks/galaxy-gravity/references/r5/SELECTION.md): the r5 source with its cost model,
budget = alpha x GALAXY_CPU_LIMIT_S, on the 21 public snapshots. Run under scripts/ops/with_lease.py --pin.

Usage: r5sweep.py build | walk | alpha ALPHA[,ALPHA...] NCRIT,NCC,NCS [REPEATS]
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('explore', Path(__file__).with_name('galaxy-r5-explore.py'))
_explore = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_explore)
error, snapshots = _explore.error, _explore.snapshots

ROOT = Path('/data/workspace/FrontierAM')
SRC = ROOT / 'tasks/galaxy-gravity/references/r5/source'
WORK = Path('/tmp/fmm-r5')
BIN = WORK / 'r5bin/solve'
OUT = WORK / 'r5.jsonl'
FLAGS = ['-O3', '-std=c++17', '-march=x86-64-v3', '-funroll-loops', '-fno-math-errno', '-fno-trapping-math',
         '-DFMM_DEFAULT_UNROLLED=1', '-DFMM_DEFAULT_AUTOTUNE=1']


def build() -> None:
    d = BIN.parent
    d.mkdir(exist_ok=True)
    for f in ('solve.cpp', 'fmm_kernels.hpp', 'fmm_unrolled.hpp', 'r5_cost.hpp'):
        (d / f).write_bytes((SRC / f).read_bytes())
    subprocess.run(['g++', *FLAGS, 'solve.cpp', '-o', 'solve'], cwd=d, check=True)
    print('built', BIN)


def run(alpha: float, thresholds: tuple, name: str, inp: Path, ref: Path, limit: float, tag: str) -> dict:
    cpu = os.environ.get('LEASE_CPUSET', '0').replace('-', ',').split(',')[0]
    pred = WORK / f'r5pred-{os.getpid()}.bin'
    env = {'PATH': '/usr/bin:/bin', 'FMM_VERBOSE': '1', 'GALAXY_CPU_LIMIT_S': f'{limit:.6f}', 'FMM_ALPHA': str(alpha),
           'FMM_NCRIT': str(thresholds[0]), 'FMM_NCC_POST': str(thresholds[1]), 'FMM_NCS': str(thresholds[2])}
    start = time.monotonic()
    proc = subprocess.Popen(['taskset', '-c', cpu, str(BIN), str(inp), str(pred)], env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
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
    row = {'tag': tag, 'case': name, 'limit_s': limit, 'alpha': alpha, 'thresholds': list(thresholds),
           'cpu_s': round(usage.ru_utime + usage.ru_stime, 4), 'rss_mib': round(usage.ru_maxrss / 1024, 1),
           'ok': (not killed) and os.waitstatus_to_exitcode(status) == 0}
    m = re.search(r'Autotune selected: order=(\d+) theta=([\d.]+) target_cpu=([\d.]+) predicted=([\d.]+) walk_m2l=(\d+)', stderr)
    if m:
        row.update(p=int(m[1]), theta=float(m[2]), target=float(m[3]), predicted=float(m[4]), walk_m2l=int(m[5]))
    m = re.search(r'FMM P=\d+ theta=[\d.]+ mac=\d+ ncells=(\d+) M2L=(\d+) P2P_CC=\d+ P2P_CS=\d+ P2P_pairs=(\d+)', stderr)
    if m:
        row.update(ncells=int(m[1]), m2l=int(m[2]), p2p_pairs=int(m[3]))
    if row['ok']:
        row['error'] = error(pred, ref)
    pred.unlink(missing_ok=True)
    row['cpu_frac'] = round(row['cpu_s'] / limit, 4)
    with OUT.open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    command = sys.argv[1]
    if command == 'build':
        build()
    elif command == 'walk':
        for name, inp, ref, limit in snapshots():
            run(0.65, (96, 96, 256), name, inp, ref, limit, 'walk')
    elif command == 'alpha':
        alphas = [float(a) for a in sys.argv[2].split(',')]
        thresholds = tuple(int(x) for x in sys.argv[3].split(','))
        repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        rows = snapshots()
        for alpha in alphas:
            for _ in range(repeats):
                for name, inp, ref, limit in rows:
                    run(alpha, thresholds, name, inp, ref, limit, 'alpha')


if __name__ == '__main__':
    main()
