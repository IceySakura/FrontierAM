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

It also flags leaked harness trees. The model runs in a container, so a `codex` process descends
from containerd rather than from its `arena.cli`, and ancestry cannot be used to pair them.
What can: a `codex` that started well before every live `develop` did belongs to a round that
was aborted. That is a heuristic, so it prints the age it judged on rather than just a verdict.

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


def start_jiffies(pid: int) -> int | None:
    try:
        return int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def leaked_harnesses(table: dict[int, str], runs: list[tuple[int, str]]) -> list[tuple[int, float, str]]:
    """A codex older than every live develop run belongs to a round that was aborted; killing
    `arena.cli` does not take the container with it. Slack keeps a run that is merely slow to
    hand its container over from being reported."""
    live = [start_jiffies(pid) for pid, _ in runs]
    live = [j for j in live if j is not None]
    if not live:
        return []
    oldest_live = min(live)
    slack = 120 * TICKS                      # a run needs a little while to start its container
    out = []
    for pid, cmd in table.items():
        if 'codex exec' not in cmd or 'node ' not in cmd:
            continue
        started = start_jiffies(pid)
        if started is not None and started < oldest_live - slack:
            out.append((pid, (oldest_live - started) / TICKS, cmd[:70]))
    return sorted(out, key=lambda r: -r[1])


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

    leaks = leaked_harnesses(table, runs)
    if leaks:
        print(f'{len(leaks)} codex process(es) older than every live run — these hold dev slots '
              f'and keep spending budget:')
        for pid, older_by, cmd in leaks:
            print(f'    kill {pid}   started {older_by/60:.0f} min before the oldest live run   {cmd}')
    else:
        print('no codex process older than the live runs')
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
