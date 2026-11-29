"""Rescore every galaxy-gravity v4 cell against the r5 anchor suite (results/BASELINE_POLICY.md, 11-27: a new
reference rescores all cells of the task version; the raw errors stay, only the anchors change). The previous score
file is kept as score.r4.json; the same scorer and per-group rule apply (scripts/grade/galaxy-v4-suite-score.py).

Usage: galaxy-r5-rescore.py REFERENCE_SUITE
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / 'tasks/galaxy-gravity/solutions/v6.3/v4'


def main() -> None:
    reference = sys.argv[1]
    for score in sorted(CELLS.glob('*/score.json')):
        old = json.loads(score.read_text())
        candidate = old.get('candidate_suite')
        if not candidate:
            print(json.dumps({'cell': score.parent.name, 'skipped': 'no candidate suite'}))
            continue
        archive = score.with_name('score.r4.json')
        if not archive.exists():
            shutil.copy2(score, archive)
        done = subprocess.run([str(ROOT / '.venv-ops/bin/python'), str(ROOT / 'scripts/grade/galaxy-v4-suite-score.py'),
                               '--store', str(ROOT / 'var/stores/store-v63'), '--reference', reference, '--candidate',
                               candidate, '--out', str(score), '--per-group'], capture_output=True, text=True, cwd=ROOT)
        new = json.loads(score.read_text()) if done.returncode == 0 else {}
        print(json.dumps({'cell': score.parent.name, 'old': json.loads(archive.read_text()).get('score'),
                          'new': new.get('score'), 'E': new.get('per_group_raw_error'),
                          'ok': done.returncode == 0, 'error': done.stderr[-300:] if done.returncode else None}))


if __name__ == '__main__':
    main()
