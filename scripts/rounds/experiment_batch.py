"""Run a new v6.3 experiment version, leaving its incumbent and all prior attempts in place.

Use nexus/.venv/bin/python scripts/rounds/experiment_batch.py TASK [--lanes 2] [--check].
With --develop-only the independent scoring service owns all final and TTS jobs.
Only the eleven formal models are scheduled. Existing completed development is reusable after a grading failure.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.store import Store, read_json, write_json
from scripts.grade.experiment_panel import MODELS

TASKS = ('blackbox-cubature-v6', 'fluorescence-deconvolution-v3', 'conic-v4')
RERUNS = ROOT / 'var/stores/store/reruns'
FORMAL = ROOT / 'var/stores/store-v63'
PUBLISH = runpy.run_path(str(ROOT / 'scripts/rounds/v63-publish.py'))
TAGS = dict(PUBLISH['MODELS'])
SCALE = ROOT / 'scripts/analyze/scale-curves.py'


def log(event, **fields):
    line = json.dumps(dict(time=datetime.now().isoformat(timespec='seconds'), event=event, **fields),
                      ensure_ascii=False)
    sys.stdout.write(line + '\n')
    sys.stdout.flush()


def panel(task):
    # Stagger the providers across the three queues.
    shift = TASKS.index(task) * 4
    models = MODELS[shift:] + MODELS[:shift]
    return [(model, mode) for mode in ('single', 'iterative') for model in models]


def readiness(task, *, singles_only=False):
    from arena.tasks import TASKS as registered  # load the registry before its operator plugins
    from arena.cli import context
    from arena.public_v63 import baseline_path, cubature_score

    _, _, runtime = context()
    target = registered[task]
    public = None if singles_only else read_json(baseline_path(task))
    if task == 'conic-v4':
        from scripts.grade.conic_v4 import load_anchors
        private = load_anchors()
        universe = {r['id'] for r in target.suite(runtime)}
        if (any(set(x) != universe for x in private.values())
                or not sum(private['strong'].values()) > sum(private['weak'].values())
                or (public is not None and not public['strong_raw'] > public['weak_raw'])):
            raise ValueError('new conic calibration incomplete')
        return len(universe), None if public is None else len(public['strong'])
    base = Store(FORMAL).active_baseline(task)
    if not base or not base['qualified'] or (public and public.get('provisional')):
        raise ValueError('missing qualified reference pair')
    parts = base['metrics']['parts']
    counts = target.lock()['cases']
    if task == 'blackbox-cubature-v6':
        n, m = counts['private'], counts['public']
        if public is not None and cubature_score(task, public['strong'], public['weak'], public['strong']) != 50:
            raise ValueError('cubature public anchors invalid')
    else:
        n, m = counts['scored'], counts['feedback']
        if public is not None and not public['weak_raw'] > public['strong_raw'] > 0:
            raise ValueError('deconvolution public anchors invalid')
    if any(parts[a]['cases'] != n or (public is not None and len(public[a]) != m) for a in ('weak', 'strong')):
        raise ValueError('incomplete anchor set')
    return n, None if public is None else m


def develop(task, model, mode, key_file):
    path = RERUNS / f'v63-{TAGS[model]}-{mode}-{task}-1.log'
    if not path.exists():
        log('requested', model=model, setting=mode, task=task)
        with path.open('xb') as out:
            subprocess.run([str(ROOT / 'bench'), '--store', str(FORMAL), 'develop', '--task', task,
                            '--model', model, '--protocol', 'v6.3', '--setting', mode, '--no-grade',
                            '--key-file', str(key_file)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=False)
    events = [json.loads(s) for s in path.read_text().splitlines() if '"develop_finished"' in s]
    if not events or events[-1]['status'] not in ('frozen', 'invalid_submission'):
        raise RuntimeError(f'{path.name}: development unmeasured; no grade or automatic paid retry')
    return path, events[-1]


def grade(task, submission, workers=2):
    if task == 'conic-v4':
        from scripts.grade.conic_v4 import suite
        return suite(submission, workers=workers)
    if task == 'blackbox-cubature-v6':
        # 256 × 30 s can exceed the whole-job cap. Keep it on each of four equal shards.
        from scripts.grade.cubature_v6 import suite
        return suite(submission, workers=workers)
    from arena.cli import run_workers
    store = Store(FORMAL)
    existing = {r['id'] for state in ('running', 'pending', 'done', 'failed') for r in store.jobs(state)
                if r['kind'] == 'candidate' and r['submission'] == submission}
    if len(existing) > 1:
        raise RuntimeError(f'{submission}: multiple previous grader jobs; review before reuse')
    job = (existing.pop() if existing else
           store.enqueue(submission, kind='candidate', isolation='shared', extra={'cap_s': 3600}))
    run_workers(SimpleNamespace(store=FORMAL, workers=1, drain=True), job_ids=[job])
    path = store.root / 'jobs/done' / f'{job}.json'
    if not path.is_file():
        raise RuntimeError(f'{job}: missing private measurement')
    result = read_json(path)
    result['candidate'] = read_json(store.result_dir(job) / 'grade/metrics.json')['parts']['candidate']
    if result.get('score') is None:
        raise RuntimeError(f'{job}: unmeasured, keep the submission for regrading')
    return result


def finish(task, model, mode, path, event, *, workers=2, snapshots=True):
    family, version = task.rsplit('-', 1)
    directory = ROOT / 'tasks' / family / 'solutions/v6.3' / version / f'{model}-{mode}-1'
    directory.mkdir(parents=True, exist_ok=True)
    score_path = directory / 'score.json'
    if event['status'] == 'invalid_submission':
        result = read_json(FORMAL / 'dev-runs' / event['run'] / 'develop_result.json')
        write_json(directory / 'develop_result.json', result)
        value, raw, mapping = 0., '未交出合规提交', '无效提交记 0'
    else:
        if not score_path.is_file():
            write_json(score_path, grade(task, event['submission'], workers))
        measured = read_json(score_path)
        value = measured['score']
        if measured.get('invalid'):
            raw, mapping = measured['invalid'], '无效提交记 0'
        elif (measured.get('candidate') or {}).get('status') == 'submission_failure':
            if value != 0:
                raise ValueError('a failed submission must have a zero verdict')
            raw, mapping = '提交未通过评测', '无效提交记 0'
        else:
            raw, mapping = PUBLISH['cell'](task, measured)
    log('measured', task=task, model=model, setting=mode, submission=event['submission'],
        raw=raw, mapping=mapping, score=value, reference=50, maximum=100)
    with (RERUNS / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([sys.executable, str(ROOT / 'scripts/rounds/v63-publish.py'), task], cwd=ROOT,
                       stdout=subprocess.DEVNULL, check=True)
    if mode == 'iterative' and snapshots:
        subprocess.run([sys.executable, str(SCALE), 'rerun', str(path), '--workers', '1'], cwd=ROOT, check=True)
        log('snapshots_graded', task=task, model=model)


def run(args):
    task = args.task
    runtime = ROOT / ('.runtime-conic-v4' if task == 'conic-v4' else '.runtime-recal')
    os.environ.update(FRONTIERAM_RUNTIME=str(runtime), FRONTIERAM_LOCAL_ONLY='1', PYTHONPATH=str(ROOT),
                      PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    n, m = readiness(task, singles_only=args.start_singles > 0)
    log('ready', task=task, private=n, feedback=m, models=len(MODELS))
    if args.check:
        return
    with (RERUNS / f'{task}-round.lock').open('a') as lock:
        # A full round can be requested while the first singles are still in development.
        fcntl.flock(lock, fcntl.LOCK_EX)
        failed = []
        grading = {}
        blocked = set()

        def one(model, mode):
            if model in blocked:
                raise RuntimeError(f'{model}: waiting for resolution of earlier unmeasured attempt')
            if args.develop_only and (RERUNS / f'v63-{TAGS[model]}-{mode}-{task}-1.log').exists():
                # The released cubature lane may already own this assignment.
                return None
            try:
                return develop(task, model, mode, args.key_file)
            except Exception:
                blocked.add(model)
                raise

        def completed(futures):
            for future in as_completed(futures):
                model, mode = futures[future]
                try:
                    value = future.result()
                except Exception as exc:
                    failed.append((model, mode))
                    log('unmeasured', task=task, model=model, setting=mode, error=str(exc))
                else:
                    if value is not None:
                        yield model, mode, value

        batch = panel(task)
        if args.start_singles:
            batch = batch[:args.start_singles]
        if args.develop_only:
            batch = [(model, mode) for model, mode in batch
                     if not (RERUNS / f'v63-{TAGS[model]}-{mode}-{task}-1.log').is_file()]
            log('remaining_developments', task=task, count=len(batch))
        with ThreadPoolExecutor(max_workers=1) as graders, ThreadPoolExecutor(max_workers=args.lanes) as developers:
            jobs = {developers.submit(one, model, mode): (model, mode) for model, mode in batch}
            for model, mode, (path, event) in completed(jobs):
                log('development_finished', task=task, model=model, setting=mode, status=event['status'])
                if not args.develop_only:
                    grading[graders.submit(finish, task, model, mode, path, event)] = model, mode
            for _ in completed(grading):
                pass
        log('batch_finished', task=task, missing=failed)
        if failed:
            raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('--key-file', type=Path, default=Path('/root/.frontieram/aihub.key'))
    parser.add_argument('--lanes', choices=(1, 2), type=int, default=2)
    parser.add_argument('--develop-only', action='store_true', help='Schedule missing developments; do not grade')
    parser.add_argument('--start-singles', type=int, choices=range(1, len(MODELS) + 1), default=0,
                        help='Run the first N singles on calibrated private data while public anchors are measured')
    parser.add_argument('--check', action='store_true', help='Check the public/private calibrations only')
    run(parser.parse_args())
