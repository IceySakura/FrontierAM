"""Rescore every trajectory-covariance v2 cell on the r2 anchors.

`results/BASELINE_POLICY.md` rule 5: when a reference changes, every cell of that task version is rescored from its
unchanged raw metric, and the old anchors and scores are archived. Each cell's score.json names the candidate suite
that produced it, so nothing is re-run here: only the merge against the new reference suite is repeated.

Usage: traj-r2-rescore.py [--reference SUITE] [--dry-run]
"""

import argparse
import json
import shutil
import subprocess

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / 'tasks/trajectory-covariance/solutions/v6.3'
SCORER = ROOT / 'scripts/grade/trajectory-suite-score.py'
STORE = ROOT / 'var/stores/store-v63'
ARCHIVE = 'score.r1-anchor.json'   # the VAR(1) reference's score, kept beside the new one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default='suite-trajectory-covariance-v2-20261215T080643Z-750cbe')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    rows = []
    for cell in sorted(p for p in CELLS.iterdir() if p.is_dir()):
        path = cell / 'score.json'
        if not path.exists():
            rows.append((cell.name, None, None, '无 score.json（无效提交记 0）'))
            continue
        old = json.loads(path.read_text())
        suite = old.get('candidate_suite')
        if not suite:
            rows.append((cell.name, old.get('score'), None, '无 candidate_suite'))
            continue
        out = Path(f'/tmp/traj-rescore-{cell.name}.json')
        result = subprocess.run([str(ROOT / '.venv-ops/bin/python'), str(SCORER), '--store', str(STORE),
                                 '--reference', args.reference, '--candidate', suite, '--out', str(out)],
                                cwd=ROOT, capture_output=True, text=True)
        if result.returncode or not out.exists():
            rows.append((cell.name, old.get('score'), None, f'评分失败：{result.stderr.strip()[-120:]}'))
            continue
        new = json.loads(out.read_text())
        rows.append((cell.name, old.get('score'), new.get('score'), ''))
        if not args.dry_run:
            if not (cell / ARCHIVE).exists():
                shutil.copy2(path, cell / ARCHIVE)
            shutil.copy2(out, path)

    width = max(len(name) for name, *_ in rows)
    show = lambda value: '—' if value is None else f'{value:.3f}'
    for name, old, new, note in rows:
        shift = '' if old is None or new is None else f'{new - old:+6.2f}'
        print(f'{name:{width}s}  旧 {show(old):>8}  新 {show(new):>8}  {shift:>7}  {note}')


if __name__ == '__main__':
    main()
