"""Measure frozen public winners with the actual weak solver. Never activate a reference.

FRONTIERAM_RUNTIME=$PWD/.runtime-recal nexus/.venv/bin/python scripts/grade/reference_check.py trajectory
or deconvolution. Run each target in a separate process. A failed official measurement stays unmeasured.
"""
import argparse
import fcntl
import json
import math
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.cli import cmd_suite, context, enqueue_reference, run_workers
from arena.operator_tasks import score_100
from arena.public_v63 import PUBLIC, _rows, baseline_path, raw_error
from arena.store import Store, read_json, write_json
from arena.tasks import TASKS

FORMAL = ROOT / 'var/stores/store-v63'
OUT = ROOT / 'var/raw/reference-checks'
TRAJ = 'trajectory-covariance-v2'
FLUOR = 'fluorescence-deconvolution-v3'
OLD_TRAJ = 'suite-trajectory-covariance-v2-20261215T080643Z-750cbe'
TARGETS = {
    'trajectory': (TRAJ, 'r3', 'tasks/trajectory-covariance/references/r3/poisson', 150, 2400, 4.),
    'deconvolution': (FLUOR, 'r5', 'var/raw/fluor-v3-r5/source', 96, 192, 1.),
}
FORMULA = 'E>=U:0; W<=E<U:50*(U-E)/(U-W); E<W:100-50*E/W'


def assessment(measured, old_u, old_w, limit):
    u, e = measured['weak_raw'], measured['strong_raw']
    if not (0 < old_w < old_u and 0 < e < u and math.isclose(u, old_u, rel_tol=1e-9, abs_tol=1e-11)):
        raise ValueError('inconsistent weak reference or invalid measurement')
    return dict(U=u, W=old_w, E=e, score=score_100(e, u, old_w), mapping=FORMULA, reference=50, maximum=100,
                improved=e < old_w, margin_s=limit, margin_pass=max(measured['max_s'].values()) <= limit)


def pair(task, runtime, split, n, version, out):
    """Both programs run in the original image. The existing ACTIVE is required and preserved."""
    public = split == 'feedback'
    store = Store(PUBLIC[task.name]['store'] if public else FORMAL)
    previous = store.active_baseline(task.name)
    if not previous:
        raise ValueError('no incumbent in this partition')
    old = read_json(baseline_path(task.name)) if public else None
    receipt = out / f'{split}-job.json'
    if receipt.is_file():
        prior_job = read_json(receipt)
        if prior_job['previous'] != previous['id']:
            raise RuntimeError(f'{split}: incumbent changed since the original measurement')
        job = prior_job['job']
    else:
        job = enqueue_reference(store, runtime, task, kind='baseline', note=f'candidate {version} {split}',
                                isolation='shared')
        write_json(receipt, dict(job=job, previous=previous['id']))
    if not (store.root / 'jobs/done' / f'{job}.json').is_file():
        run_workers(SimpleNamespace(store=store.root, workers=1, drain=True), job_ids=[job])
    done = read_json(store.root / 'jobs/done' / f'{job}.json')
    baseline = read_json(store.baseline_root(task.name) / done['submission'] / 'baseline.json')
    if (store.active_baseline(task.name)['id'] != previous['id'] or not done.get('qualified')
            or baseline['job'] != job or done['task'] != task.name):
        raise RuntimeError(f'{split}: incumbent changed or no usable pair, see {job}')
    parts = baseline['metrics']['parts']
    result = dict(task=task.name, reference_version=version, job=job, slot=baseline['slot'], baseline=done['submission'],
                  previous=previous['id'], cases=n, max_s={})
    for which in ('weak', 'strong'):
        part = parts[which]
        if part['status'] != 'ok' or part['cases'] != n or part['failures']:
            raise ValueError(f'{job}: incomplete {which} reference')
        if task.name == FLUOR and part['data'] != split:
            raise ValueError('wrong fluorescence split')
        result['max_s'][which] = part['max_wall_s']
        result[which + '_raw'] = part['raw_error']
        if public:
            rows = _rows(task, store, {'shards': [{'job': job}]}, {}, which)
            if (len(rows) != n or {r['id'] for r in rows} != {r['id'] for r in old[which]}
                    or not all(r['status'] == 'passed' and math.isfinite(r['accuracy']) for r in rows)
                    or not math.isclose(raw_error(task.name, rows), part['raw_error'], abs_tol=1e-10)):
                raise ValueError(f'{job}: feedback records do not match official grader')
            result[which] = rows
    if public:
        result['previous_job'] = old['job']
        return result, old['weak_raw'], old['strong_raw']
    prior = previous['metrics']['parts']
    return result, prior['weak']['raw_error'], prior['strong']['raw_error']


def trajectory_suite(task, n, version, out):
    """The production trajectory scorer and TTS use a reference suite rather than ACTIVE."""
    if len(task.case_ids()) != n:
        raise ValueError('not the formal trajectory pool')
    args = SimpleNamespace(store=FORMAL, task=TRAJ, shards=7, slots=None, cases=None, reference=True,
                           submission=None, isolation='shared', cap_s=3600, hold=False)
    # Only this scheduling process uses the candidate when freezing the two source trees.
    # Graders read the frozen pair; no configuration or pointer is changed in the repository.
    receipt = out / 'scored-job.json'
    if receipt.is_file():
        record = read_json(FORMAL / 'suites' / (read_json(receipt)['suite'] + '.json'))
    else:
        old = TASKS[TRAJ]
        try:
            TASKS[TRAJ] = task
            record = cmd_suite(args)
        finally:
            TASKS[TRAJ] = old
        write_json(receipt, dict(suite=record['id'], previous=OLD_TRAJ))
    jobs = [s['job'] for s in record['shards']]
    run_workers(SimpleNamespace(store=FORMAL, workers=1, drain=True), job_ids=jobs)
    times = {'weak': [], 'strong': []}
    ids = []
    for job in jobs:
        done = read_json(FORMAL / 'jobs/done' / f'{job}.json')
        if done['submission'] != record['submission'] or done.get('suite') != record['id']:
            raise ValueError('wrong reference submission')
        ids.extend(done['case_ids'])
        parts = read_json(FORMAL / 'results' / job / 'grade/metrics.json')['parts']
        for which in times:
            part = parts[which]
            if part['status'] != 'ok' or part['cases'] != len(done['case_ids']) or part['failures']:
                raise ValueError(f'{job}: incomplete {which} measurement')
            times[which].append(part['max_wall_s'])
    if len(ids) != n or set(ids) != set(task.case_ids()):
        raise ValueError('wrong reference coverage')
    merge = runpy.run_path(str(ROOT / 'scripts/grade/trajectory-suite-score.py'))['merged']
    prior, new = merge(FORMAL, OLD_TRAJ), merge(FORMAL, record['id'])
    result = dict(task=TRAJ, reference_version=version, suite=record['id'], previous=OLD_TRAJ, cases=n,
                  max_s={k: max(v) for k, v in times.items()})
    for which in times:
        cells = new[which]['cells']
        if len(cells) != 30 or set(cells) != set(prior[which]['cells']) or any(m != 80 for _, m in cells.values()):
            raise ValueError('expected 30 cells with 80 parent chains each')
        result[which + '_raw'] = new[which]['raw_error']
    return result, prior['weak']['raw_error'], prior['strong']['raw_error']


def run(target):
    name, version, source, public_n, private_n, limit = TARGETS[target]
    original = TASKS[name]
    refs = dict(original.spec['references'], strong='repo:' + source)
    task = type(original)(dict(original.spec, references=refs))
    out = OUT / f'{name}-{version}'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'measure.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for split, n in [('feedback', public_n), ('scored', private_n)]:
            dest = out / f'{split}.json'
            if dest.is_file():
                result = read_json(dest)
            else:
                for key, value in PUBLIC[name]['env'].items():
                    if split == 'feedback':
                        os.environ[key] = value
                    else:
                        os.environ.pop(key, None)
                _, _, runtime = context()
                if name == TRAJ and split == 'scored':
                    result, u, w = trajectory_suite(task, n, version, out)
                else:
                    result, u, w = pair(task, runtime, split, n, version, out)
                result.update(assessment(result, u, w, limit))
                write_json(dest, result)
            print(split, json.dumps({k: v for k, v in result.items() if k not in ('weak', 'strong')}), flush=True)
            if not result['improved'] or not result['margin_pass']:
                print('Existing reference retained; no further measurements.', flush=True)
                return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=TARGETS)
    run(parser.parse_args().target)
