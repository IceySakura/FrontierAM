#!/usr/bin/env python3
"""Tell a development run that is working from one that is merely alive.

On 2026-12-09 three runs sat for eight minutes with their `arena.cli` processes up, their logs
empty and their dev-run directories at 4 KiB, and were reported as "running" twice. They were
queued behind dev slots still held by harness trees from rounds that had been aborted: killing
`arena.cli` leaves the ATR harness and its `codex` child in a separate process tree, and those
keep the slot and keep spending budget.

So the presence of a process proves nothing. This samples what actually moves:

  - the size of its dev-run directory, which is the real signal, and
  - CPU time of the `arena.cli` process, which stays near zero because the work happens inside
    a container, so it is shown only as a secondary hint.

twice, `--for` seconds apart. A run whose directory does not grow is STALLED.

It also flags leaked containers. The model runs in a container, so a `codex` process descends
from containerd rather than from its `arena.cli`, and ancestry cannot pair them. Start time
cannot either: three runs that queue behind a blocked slot all get their containers within the
same second. What does pair them is the workspace each container mounts, which names the task
and the run. A container whose run has no live `arena.cli` is a leak, whatever its age -- that
catches a round aborted a minute ago, which the earlier age rule did not.

    python3 scripts/ops/watch_dev_runs.py                 # one 30 s sample
    python3 scripts/ops/watch_dev_runs.py --for 120
    python3 scripts/ops/watch_dev_runs.py --leaks-only
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV_RUNS = ROOT / 'var/stores/store-v63/dev-runs'
TICKS = 100.0  # jiffies per second, the usual kernel setting


def procs() -> dict[int, str]:
    out = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            out[int(p.name)] = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            pass
    return out


def cpu_seconds(pid: int) -> float | None:
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    except (OSError, IndexError):
        return None
    return (int(fields[11]) + int(fields[12])) / TICKS       # utime + stime, 0-indexed after state


def ppid(pid: int) -> int | None:
    try:
        return int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file()) if path.is_dir() else 0


def newest_run_dir(task: str) -> Path | None:
    cands = sorted(DEV_RUNS.glob(f'dev-{task}-*'), key=lambda p: p.name, reverse=True)
    return cands[0] if cands else None


def containers() -> list[tuple[str, str]]:
    """Each harness container mounts its run's workspace, so the mount names the run."""
    ps = subprocess.run(['docker', 'ps', '--format', '{{.ID}}'], capture_output=True, text=True)
    if ps.returncode != 0:
        return []
    out = []
    for cid in ps.stdout.split():
        ins = subprocess.run(['docker', 'inspect', '-f',
                              '{{range .Mounts}}{{.Source}} {{end}}', cid],
                             capture_output=True, text=True)
        m = re.search(r'dev-([a-z0-9.-]+-\d{8}T\d{6}Z-[0-9a-f]+)', ins.stdout)
        if m:
            out.append((cid, m.group(1)))
    return out


def leaked_containers(runs: list[tuple[int, str]]) -> list[tuple[str, str]]:
    """A harness container whose task has no live `arena.cli ... develop` holds a dev slot and
    keeps spending budget for a round nobody is waiting for."""
    live_tasks = {task for _, task in runs}
    return [(cid, run) for cid, run in containers()
            if not any(run.startswith(t + '-') for t in live_tasks)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--for', dest='window', type=int, default=30, help='seconds between the two samples')
    ap.add_argument('--leaks-only', action='store_true')
    args = ap.parse_args()

    table = procs()
    runs: list[tuple[int, str]] = []
    for pid, cmd in table.items():
        m = re.search(r'arena\.cli .*develop --task (\S+)', cmd)
        if m and 'uv run' not in cmd:
            runs.append((pid, m.group(1)))

    leaks = leaked_containers(runs)
    if leaks:
        print(f'{len(leaks)} harness container(s) with no live run — these hold dev slots and keep '
              f'spending budget:')
        for cid, run in leaks:
            print(f'    docker rm -f {cid}    was running {run}')
    else:
        print(f'no leaked harness container ({len(containers())} container(s), '
              f'{len(runs)} live run(s))')
    if args.leaks_only:
        return 1 if leaks else 0

    if not runs:
        print('no development run in flight')
        return 0

    before = {pid: (cpu_seconds(pid), dir_bytes(newest_run_dir(task) or Path('/nonexistent')))
              for pid, task in runs}
    print(f'\nsampling {len(runs)} run(s) over {args.window}s ...')
    time.sleep(args.window)

    stalled = 0
    for pid, task in sorted(runs, key=lambda r: r[1]):
        d = newest_run_dir(task)
        cpu0, sz0 = before[pid]
        cpu1, sz1 = cpu_seconds(pid), dir_bytes(d or Path('/nonexistent'))
        dcpu = (cpu1 - cpu0) if None not in (cpu0, cpu1) else 0.0
        dsz = sz1 - sz0
        moving = dcpu > 0.05 or dsz > 0
        stalled += not moving
        print(f'  {"OK     " if moving else "STALLED"} {task:26s} cpu +{dcpu:5.2f}s  dir {sz1/1e6:7.2f} MB '
              f'({dsz/1e3:+.0f} KB)  {d.name if d else "no dev-run dir"}')
    if stalled:
        print(f'\n{stalled} run(s) alive but not working. A queued run is usually waiting on a dev slot '
              f'held by a leaked harness tree; check the list above.')
    return 1 if (stalled or leaks) else 0


if __name__ == '__main__':
    sys.exit(main())
