"""Bound private cubature grading by splitting the same frozen program into four 64-case jobs.

Use nexus/.venv/bin/python scripts/grade/cubature_v6.py JOB to complete an unmeasured
whole-job timeout. No model calls, new development, partial scores, or v3 suite changes.
"""
import argparse
import fcntl
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.store import Store, read_json, write_json
from arena.tasks import TASKS
from arena.operator_drivers.blackbox_cubature import paired_result
from scripts.grade.experiment_panel import existing_suite

TASK = 'blackbox-cubature-v6'
STORE = ROOT / 'var/stores/store-v63'
SHARDS = 4


def merge(shards, baseline):
    """A shard has no score. Only apply clipping and dimension weights to the complete paired pool."""
    if not baseline['qualified'] or baseline['task'] != TASK:
        raise ValueError('missing qualified v6 baseline')
    refs = baseline['metrics']['parts']
    weak, strong = (refs[k]['rows'] for k in ('weak', 'strong'))
    universe = {r['id']: (r['family'], r['dimension']) for r in strong}
    if len(shards) != SHARDS or len(universe) != 256:
        raise ValueError('wrong number of shards or cases')
    reason = 'no executable run.sh in the submission'
    if all(p.get('data') == 'private' and p.get('status') == 'submission_failure'
           and p.get('reason') == reason and not p.get('rows') for _, p in shards):
        return dict(status='submission_failure', score=0., candidate=shards[0][1], reasons=[reason])
    rows = {}
    for ids, part in shards:
        if part.get('data') != 'private' or part.get('status') not in ('ok', 'submission_failure'):
            raise ValueError('wrong partition or unmeasured shard')
        group = part['rows']
        if (len(ids) != 64 or part.get('cases') != len(group) or len(group) != len(ids)
                or set(ids) != {r['id'] for r in group} or rows.keys() & set(ids)):
            raise ValueError('incomplete or overlapping shards')
        for r in group:
            if universe.get(r['id']) != (r['family'], r['dimension']) or type(r.get('ok')) is not bool:
                raise ValueError('mismatched case or missing verdict')
            if (not 0 <= r['queries'] <= 2048 or not math.isfinite(r['elapsed_sec'])
                    or (r['ok'] and not math.isfinite(r['log10_rel_error']))):
                raise ValueError('invalid query or timing record')
            rows[r['id']] = r
        bad = sum(not r['ok'] for r in group)
        if bad != part['failures'] or (bad > 0) != (part['status'] == 'submission_failure'):
            raise ValueError('case verdicts disagree with shard')
    if rows.keys() != universe.keys():
        raise ValueError('unmeasured private cases')
    ordered = [rows[i] for i in universe]
    failed = [r for r in ordered if not r['ok']]
    candidate = dict(cases=len(ordered), data='private', failures=len(failed), rows=ordered,
                     max_wall_s=max(r['elapsed_sec'] for r in ordered), raw_error=None)
    if failed:
        reason = f'{len(failed)} cases failed; first {failed[0]["id"]}: {failed[0]["error"]}'
        candidate.update(status='submission_failure', reason=reason)
        return dict(status='submission_failure', score=0., candidate=candidate, reasons=[reason])
    result = paired_result(ordered, weak, strong, TASKS[TASK].guard)
    candidate.update(status='ok', reason=None)
    return dict(status='ok', score=result['score'], candidate=candidate, rescored=result)


def suite(submission, workers=2):
    from arena.cli import cmd_suite, run_workers

    store = Store(STORE)
    baseline = store.active_baseline(TASK)
    if store.submission(submission)['task'] != TASK or TASKS[TASK].data_set() != 'private':
        raise ValueError('not a private v6 candidate')
    args = SimpleNamespace(store=STORE, task=TASK, shards=SHARDS, slots=None, cases=None,
                           reference=False, submission=submission, isolation='shared', cap_s=3600, hold=False)
    record = existing_suite(args) or cmd_suite(args)
    jobs = [s['job'] for s in record['shards']]
    run_workers(SimpleNamespace(store=STORE, workers=workers, drain=True), job_ids=jobs)
    shards = []
    for job in jobs:
        path = STORE / 'jobs/done' / (job + '.json')
        if not path.exists():
            raise RuntimeError(f'{job} missing; leave the whole measurement unscored')
        info = read_json(path)
        if (info['submission'], info['suite'], info['status']) != (submission, record['id'], 'shard'):
            raise ValueError('wrong submission or suite')
        part = read_json(store.result_dir(job) / 'grade/metrics.json')['parts']['candidate']
        shards.append((info['case_ids'], part))
    if store.active_baseline(TASK)['id'] != baseline['id']:
        raise RuntimeError('baseline changed while grading')
    return dict(task=TASK, candidate_suite=record['id'], baseline=baseline['id'], submission=submission,
                complete=True, **merge(shards, baseline))


def recover(job):
    from scripts.paper.round_status import events
    from scripts.rounds.experiment_batch import MODELS, RERUNS, TAGS, finish

    previous = read_json(STORE / 'jobs/failed' / (job + '.json'))
    if (previous['task'], previous['kind'], previous['status'], previous['reason']) != (
            TASK, 'candidate', 'unmeasured', 'evaluation_cap'):
        raise ValueError('expected a whole-program evaluation cap, not a candidate verdict')
    submission = previous['submission']
    meta = Store(STORE).submission(submission)
    model, mode = meta['model'], meta['setting']
    if model not in MODELS or meta['protocol'] != 'v6.3' or mode not in ('single', 'iterative'):
        raise ValueError('not a formal model or setting')
    path = RERUNS / f'v63-{TAGS[model]}-{mode}-{TASK}-1.log'
    event = list(events(path))[-1]
    if (event['status'], event['submission'], event['run']) != ('frozen', submission, meta['dev_run']):
        raise ValueError('original freeze and score job disagree')
    folder = ROOT / 'tasks/blackbox-cubature/solutions/v6.3/v6' / f'{model}-{mode}-1'
    with (RERUNS / f'{job}-recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / 'score.json').exists():
            return
        result = suite(submission)
        write_json(folder / 'score.json', dict(superseded_job=job, **result))
        finish(TASK, model, mode, path, event)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job')
    recover(parser.parse_args().job)
