"""Follow one experimental cohort without ever invoking a model.

One process grades frozen finals, another grades eligible test snapshots. Both
also sweep previously frozen work at startup, including jobs in the store
before a controller was interrupted. Only the designated development process
can produce new work. An empty queue while it is running is not completion.
"""
import argparse
import fcntl
import os
import runpy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# arena.runtime binds the selected profile at import, including via board_revision.
if __name__ == '__main__':
    os.environ['FRONTIERAM_RUNTIME'] = str(ROOT / ('.runtime-conic-v4' if 'conic-v4' in sys.argv[1:] else '.runtime-recal'))
from arena.cli import run_workers
from arena.store import Store, read_json, write_json
from scripts.paper.round_status import events, observe
from scripts.rounds.board_revision import wait_for
from scripts.rounds.experiment_batch import RERUNS, SCALE, TAGS, TASKS, finish, log, panel, readiness


def snapshot_jobs(scale, task, path):
    """Return only jobs for the listed attempt. Reuse the original snapshot identities."""
    rows = scale['rerun_rows']([str(path)])
    with (scale['OUT'] / 'register.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        scale['register']([task], rows)
        scale['grade']([task], workers=1, queue_only=True, rows=rows)
    reg = scale['load']('registry.json')
    queued = scale['load']('queued.json')
    store = Store(scale['CURVES'])
    jobs, suites = [], []
    attempted = 0
    for row in rows:
        if task in scale['CHECKPOINT_TASKS'] and not row['checkpoint']:
            continue
        if not row['archive_present']:
            if row['public_status'] != 'invalid_submission':
                raise ValueError(f"{scale['key'](row)}: missing source")
            continue
        attempted += 1
        submission = reg[scale['key'](row)]
        if store.submission(submission)['status'] == 'invalid_submission':
            continue
        entry = queued[submission]
        if 'suite' in entry:
            suite = read_json(store.root / 'suites' / (entry['suite'] + '.json'))
            if suite['submission'] != submission or suite['task'] != task:
                raise ValueError('mismatched snapshot suite')
            jobs.extend(s['job'] for s in suite['shards'])
            suites.append(suite)
        else:
            jobs.append(entry['job'])
    if len(jobs) != len(set(jobs)):
        raise ValueError('a private job is bound to more than one snapshot')
    return store, jobs, suites, attempted


def snapshots(scale, task, model, path, workers):
    store, jobs, suites, attempted = snapshot_jobs(scale, task, path)
    if jobs:
        run_workers(SimpleNamespace(store=store.root, workers=workers, drain=True), job_ids=jobs)
    for job in jobs:
        done = read_json(store.root / 'jobs/done' / (job + '.json'))
        if done['task'] != task or (done['kind'] == 'candidate' and done.get('score') is None):
            raise RuntimeError(f'{job}: unmeasured private test')
    for suite in suites:
        output = scale['OUT'] / 'suite-scores' / (suite['id'] + '.json')
        if scale['rejected'](suite):
            score = dict(score=0., status='invalid_submission')
        else:
            from arena.cli import cmd_suite_report
            cmd_suite_report(SimpleNamespace(store=store.root, suite=suite['id']))
            report = read_json(store.root / 'suites' / (suite['id'] + '.report.json'))
            score = scale['conic_score'](report)
        if score.get('score') is None:
            raise RuntimeError(f"{suite['id']}: incomplete conic subset")
        write_json(output, score)
    log('snapshots_graded', task=task, model=model, snapshots=attempted)


def process(task, model, mode, phase, scale, workers):
    row, _ = observe('new_version', task, model, mode, 1)
    if row['state'] not in ('invalid_submission', 'frozen', 'graded'):
        return False
    path = RERUNS / f'v63-{TAGS[model]}-{mode}-{task}-1.log'
    if phase == 'tts':
        snapshots(scale, task, model, path, workers)
    elif row['state'] != 'graded':
        finish(task, model, mode, path, list(events(path))[-1], workers=workers, snapshots=False)
    return True


def follow(task, phase, developer, workers):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    pending = {(model, mode) for model, mode in panel(task) if phase == 'final' or mode == 'iterative'}
    failed = []
    scale = runpy.run_path(str(SCALE)) if phase == 'tts' else None
    changed, closed = threading.Event(), threading.Event()

    class AttemptLog(FileSystemEventHandler):
        def on_modified(self, event):
            name = Path(event.src_path).name
            if name.startswith('v63-') and name.endswith(f'-{task}-1.log'):
                changed.set()

    def end():
        wait_for([developer] if developer else [])
        closed.set()
        changed.set()

    observer = Observer()
    observer.schedule(AttemptLog(), str(RERUNS), recursive=False)
    observer.start()
    threading.Thread(target=end, daemon=True).start()
    changed.set()
    try:
        while pending:
            changed.wait()
            changed.clear()
            last = closed.is_set()
            for model, mode in panel(task):
                if (model, mode) not in pending:
                    continue
                try:
                    if not process(task, model, mode, phase, scale, workers):
                        continue
                except Exception as exc:
                    failed.append((model, mode))
                    log('unmeasured', task=task, model=model, setting=mode, phase=phase, error=str(exc)[:300])
                pending.remove((model, mode))
            if last:
                break
    finally:
        observer.stop()
        observer.join()
    log('grading_finished', task=task, phase=phase, missing=sorted(pending) + failed)
    if pending or failed:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('phase', choices=('final', 'tts'))
    parser.add_argument('--developer', type=int, help='Developer PID; omit for a one-shot sweep')
    parser.add_argument('--after', type=int, help='Wait for an earlier single-purpose grader without holding a slot')
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    opts = parser.parse_args()
    os.environ.update(FRONTIERAM_LOCAL_ONLY='1', PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    with (RERUNS / f'{opts.task}-{opts.phase}-grading.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        readiness(opts.task)
        log('grading_ready', task=opts.task, phase=opts.phase, after=opts.after)
        if opts.after:
            wait_for([opts.after])
        follow(opts.task, opts.phase, opts.developer, opts.workers)
