#!/usr/bin/env python3
"""Check that the harness interpreter can actually start a development run.

Round 2 lost half an hour to this. `arena.cli develop` imports nexus, which pulls in a long
lazy chain, and `.venv-harbor` was missing five packages it needs. Every failure looked the
same from outside: the run "finished" in two seconds with status `unmeasured`, and the reason
sat at the bottom of the run's own job.log where nobody looks until they go digging.

Two further traps this encodes:

  - The system python3 has none of it. `.venv-harbor/bin/python` is the harness interpreter.
  - Importing `nexus` from the repository root gets `./nexus`, the source checkout, as a
    namespace package, not `.runtime/nexus`, the deployed copy. So this check runs from
    elsewhere and puts the deployed copy first, the way arena does.

Two checks, both of which look like a slow round rather than a failure when they are wrong:
whether the harness interpreter can import, and whether anything is going to pick up a queued
grading job.

    python3 scripts/ops/preflight_env.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / '.venv-harbor/bin/python'
RUNTIME = ROOT / '.runtime/nexus'
ENTRY = 'nexus.extensions.tasks.frontieram_offline.verification'


def imports_ok() -> bool:
    if not HARNESS.exists():
        print(f'  FAIL  harness interpreter — {HARNESS} does not exist')
        return False
    with tempfile.TemporaryDirectory() as tmp:
        probe = subprocess.run(
            [str(HARNESS), '-c', f'import sys; sys.path.insert(0, {str(RUNTIME)!r}); import {ENTRY}'],
            cwd=tmp, capture_output=True, text=True)
    ok = probe.returncode == 0
    print(f"  {'PASS' if ok else 'FAIL'}  harness imports {ENTRY}")
    if not ok:
        tail = [l for l in probe.stderr.splitlines() if l.strip()][-1:]
        print(f"        {tail[0] if tail else probe.stderr[-200:]}")
        print(f'        fix: uv pip install --python {HARNESS.relative_to(ROOT)} <the named package>')
    return ok


def worker_ok(store: Path, tasks: list[str]) -> bool:
    """A queued grading job with nobody to take it looks exactly like a slow round.

    A worker that is running but was started with --task filters that exclude your task looks
    the same, so compare the tasks asked about against the filters on the live command lines.
    """
    running = subprocess.run(['pgrep', '-af', 'arena.cli.*grade-worker'], capture_output=True, text=True)
    lines = [l for l in running.stdout.splitlines() if l.strip()]
    covered: set[str] | None = set()
    for line in lines:
        words = line.split()
        filters = {w for i, w in enumerate(words) if i and words[i - 1] == '--task'}
        if not filters:
            covered = None  # an unfiltered worker takes everything
            break
        covered |= filters
    pending = sorted(json.loads(p.read_text()).get('task', '?')
                     for p in (store / 'jobs/pending').glob('*.json')) if (store / 'jobs/pending').is_dir() else []
    if not lines:
        print(f'  FAIL  grade worker — none running, {len(pending)} job(s) pending')
        print(f'        fix: {HARNESS.relative_to(ROOT)} -m arena.cli --store {store.relative_to(ROOT)} '
              f'grade-worker --task <task> [--task ...] --workers 3 &')
        return False
    scope = 'every task' if covered is None else ', '.join(sorted(covered))
    missed = [] if covered is None else [t for t in tasks if t not in covered]
    ok = not missed
    print(f"  {'PASS' if ok else 'FAIL'}  grade worker — {len(lines)} running, covering {scope}; "
          f"{len(pending)} job(s) pending")
    if missed:
        print(f"        not covered: {', '.join(missed)} — a job for these would sit in the queue")
    return ok


def stale_harnesses() -> tuple[bool, str]:
    """A codex container left behind by an aborted round holds a dev slot, so the next round
    queues behind it with its `arena.cli` up and nothing happening. That cost eight minutes and
    two wrong status reports on 2026-12-09; watch_dev_runs.py knows how to spot it."""
    import subprocess
    r = subprocess.run([sys.executable, str(Path(__file__).with_name('watch_dev_runs.py')),
                        '--leaks-only'], capture_output=True, text=True)
    first = (r.stdout.strip().splitlines() or [''])[0]
    return r.returncode == 0, first


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--store', default='var/stores/store-v63')
    ap.add_argument('--task', action='append', default=[],
                    help='a task a round is about to be run on; repeatable')
    args = ap.parse_args()
    good = imports_ok()
    good &= worker_ok(ROOT / args.store, args.task)
    clean, detail = stale_harnesses()
    print(f"  {'PASS' if clean else 'FAIL'}  no dev slot held by an aborted round — {detail}")
    if not clean:
        print('        fix: python3 scripts/ops/watch_dev_runs.py --leaks-only  (it prints the kills)')
    good &= clean
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
