"""Rescore every trajectory-covariance v2 cell on the r2 anchors.

`results/BASELINE_POLICY.md` rule 5: when a reference changes, every cell of that task version is rescored from its
unchanged raw metric, and the old anchors and scores are archived. Each cell's score.json names the candidate suite
that produced it, so nothing is re-run here: only the merge against the new reference suite is repeated.

Usage: traj-r2-rescore.py [--reference SUITE] [--dry-run]
       FRONTIERAM_RUNTIME=$PWD/.runtime-recal nexus/.venv/bin/python scripts/rounds/traj-r2-rescore.py --feedback
"""

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / 'tasks/trajectory-covariance/solutions/v6.3'
SCORER = ROOT / 'scripts/grade/trajectory-suite-score.py'
STORE = ROOT / 'var/stores/store-v63'
ARCHIVE = 'score.r1-anchor.json'   # the VAR(1) reference's score, kept beside the new one
TASK = 'trajectory-covariance-v2'


def feedback(dry_run):
    """Recalibrate future public tests. Leave historical observations and the private suite untouched."""
    sys.path.insert(0, str(ROOT))
    from arena.cli import context, freeze_reference, run_workers
    from arena.public_v63 import PUBLIC, _rows, baseline_path, raw_error
    from arena.store import Store, read_json, utc, write_json
    from arena.tasks import TASKS

    os.environ.update(PUBLIC[TASK]['env'])
    _, _, runtime = context()
    task = TASKS[TASK]
    if task.reference_dir('strong') != ROOT / 'tasks/trajectory-covariance/references/r2/var':
        raise ValueError('r2 is not configured')
    store = Store(PUBLIC[TASK]['store'])
    path = baseline_path(TASK)
    old = read_json(path)
    if old.get('reference_version') == 'r2' or dry_run:
        print({key: old.get(key) for key in ('reference_version', 'job', 'weak_raw', 'strong_raw')})
        return
    sub = freeze_reference(store, runtime, task, kind='baseline')
    job = store.enqueue(sub, kind='baseline', isolation='shared', note='r2 feedback calibration')
    completed = run_workers(SimpleNamespace(store=store.root, workers=1, drain=True), job_ids=[job])
    if len(completed) != 1 or not completed[0].get('qualified'):
        raise RuntimeError(f'feedback unmeasured: {job}')
    record = {'id': job, 'task': TASK, 'submission': sub, 'shards': [{'job': job}]}
    baseline = dict(task=TASK, job=job, slot=None, created_utc=utc(), provisional=False, reference_version='r2')
    for which in ('weak', 'strong'):
        rows = _rows(task, store, record, {}, which)
        if (len(rows) != 150 or {r['id'] for r in rows} != {r['id'] for r in old[which]}
                or not all(r['status'] == 'passed' and math.isfinite(r['accuracy']) for r in rows)):
            raise ValueError(f'feedback set or grading mismatch: {which}')
        baseline[which], baseline[which + '_raw'] = rows, raw_error(TASK, rows)
    if (not math.isclose(baseline['weak_raw'], old['weak_raw'], abs_tol=1e-12)
            or not 0 < baseline['strong_raw'] < old['strong_raw'] < old['weak_raw']
            or max(r['seconds'] for r in baseline['strong']) > 4):
        raise ValueError('unexpected public anchors or timing; old feedback kept')
    archive = path.with_name(f'{TASK}.r1-{old["job"]}.json')
    with (ROOT / 'var/stores/store/reruns/publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read_json(path) != old or store.active_baseline(TASK)['job'] != old['job']:
            raise ValueError('feedback changed during calibration')
        if not archive.exists():
            shutil.copy2(path, archive)
        if read_json(archive) != old:
            raise ValueError('existing archive differs')
        store.activate_baseline(TASK, sub)
        write_json(path, baseline)
    print({key: baseline[key] for key in ('job', 'weak_raw', 'strong_raw')})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default='suite-trajectory-covariance-v2-20261215T080643Z-750cbe')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--feedback', action='store_true', help='only update the public feedback anchors')
    args = parser.parse_args()
    if args.feedback:
        return feedback(args.dry_run)

    rows, pending = [], {}
    for cell in sorted(p for p in CELLS.iterdir() if p.is_dir()):
        path = cell / 'score.json'
        if not path.exists():
            rows.append((cell.name, None, None, '无评分文件，不推断分数'))
            continue
        old = json.loads(path.read_text())
        suite = old.get('candidate_suite')
        if not suite:
            raise ValueError(f'{cell.name}: no candidate_suite')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'score.json'
            subprocess.run([str(ROOT / '.venv-ops/bin/python'), str(SCORER), '--store', str(STORE),
                            '--reference', args.reference, '--candidate', suite, '--out', str(out)],
                           cwd=ROOT, capture_output=True, check=True)
            new = json.loads(out.read_text())
        if (not new['anchors_ok'] or new.get('score') is None or new['candidate'] != old['candidate']
                or new['weak']['cases'] != 2400 or new['strong']['cases'] != 2400):
            raise ValueError(f'{cell.name}: changed metric, incomplete anchors or unmeasured')
        rows.append((cell.name, old.get('score'), new.get('score'), ''))
        if old.get('reference_suite') != args.reference:
            pending[path] = new

    if not args.dry_run:
        for path, new in pending.items():
            if not path.with_name(ARCHIVE).exists():
                shutil.copy2(path, path.with_name(ARCHIVE))
            tmp = path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(new, indent=1) + '\n')
            tmp.replace(path)

    width = max(len(name) for name, *_ in rows)
    show = lambda value: '—' if value is None else f'{value:.3f}'
    for name, old, new, note in rows:
        shift = '' if old is None or new is None else f'{new - old:+6.2f}'
        print(f'{name:{width}s}  旧 {show(old):>8}  新 {show(new):>8}  {shift:>7}  {note}')


if __name__ == '__main__':
    main()
