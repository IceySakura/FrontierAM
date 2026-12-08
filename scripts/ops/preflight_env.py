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

    python3 scripts/ops/preflight_env.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / '.venv-harbor/bin/python'
RUNTIME = ROOT / '.runtime/nexus'
ENTRY = 'nexus.extensions.tasks.frontieram_offline.verification'


def main() -> int:
    if not HARNESS.exists():
        print(f'  FAIL  harness interpreter — {HARNESS} does not exist')
        return 1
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
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
