"""Conic v4: pair the original core and new measurements by case, then score on the requested set."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.conic_v4 import paired_rates, score
from arena.store import Store, read_json, write_json
from scripts.grade.experiment_panel import existing_suite

TASK = 'conic-v4'
STORE = ROOT / 'var/stores/store-v63'
RUNTIME = ROOT / '.runtime-conic-v4'
ADDON = ROOT / 'var/raw/experiment-variants/conic-v4-final/scored'
CORE_WEAK = STORE / 'suites/suite-conic-20261126T100025Z-507120.report.json'
CORE_STRONG = ROOT / 'tasks/conic/analysis/conic-per-case-summary.csv'


def load_anchors():
    """Use the actual verdicts, not a solver's time limit as a proxy for success."""
    if (ADDON / 'paired-controls.json').exists():
        return read_json(ADDON / 'paired-controls.json')
    with CORE_STRONG.open() as f:
        strong = {r['case_id']: r['reference_solved'] == '1' for r in csv.DictReader(f)}
    weak = {r['case_id']: r['success'] for r in read_json(CORE_WEAK)['cases']}
    anchors = {'weak': weak, 'strong': strong}
    task_root = Path(read_json(RUNTIME / 'conic-profile.json')['task_root'])
    frozen = read_json(task_root / 'tests/private/score-anchor.json')
    for role, by_case in anchors.items():
        extra = read_json(ADDON / f'{role}.json')['cases']
        by_case.update({r['case_id']: r['success'] for r in extra})
        if (len(by_case) != frozen['total_cases']
                or sum(by_case.values()) != frozen['core'][role] + frozen['extension'][role]):
            raise ValueError(f'incomplete {role} measurements')
    return anchors


def rate_record(cases, anchors):
    mine = {r['case_id']: r['success'] for r in cases}
    if len(mine) != len(cases) or any(type(v) is not bool for v in mine.values()):
        raise ValueError('duplicate or incomplete conic-v4 results')
    rates = paired_rates(mine, **anchors)
    if rates is None:
        raise ValueError('missing paired control')
    p, p0, pb = rates
    value = score(p, p0, pb)
    if value is None:
        raise ValueError('unordered anchors')
    return dict(status='ok', cases=len(mine), successes=sum(mine.values()), p=p, p0=p0, p_B=pb,
                raw_error=p, score=value, complete=True, rule='weak-anchor')


def suite(submission, workers=1):
    from arena.cli import cmd_suite, cmd_suite_report, context, run_workers
    from arena.tasks import TASKS

    _, _, runtime = context()
    task, store = TASKS[TASK], Store(STORE)
    instances = task.suite(runtime)
    if Path(runtime['profile_path']).parent != RUNTIME:
        raise ValueError(f'run under FRONTIERAM_RUNTIME={RUNTIME}')
    if store.submission(submission)['task'] != TASK:
        raise ValueError('wrong task')
    args = SimpleNamespace(store=STORE, task=TASK, shards=7, slots=None, cases=None, reference=False,
                           submission=submission, isolation='shared', cap_s=3600, hold=False)
    record = existing_suite(args) or cmd_suite(args)
    jobs = [s['job'] for s in record['shards']]
    run_workers(SimpleNamespace(store=STORE, workers=workers, drain=True), job_ids=jobs)
    cmd_suite_report(SimpleNamespace(store=STORE, suite=record['id']))
    report = read_json(STORE / 'suites' / f'{record["id"]}.report.json')
    if not report['complete'] or len(report['cases']) != len(instances):
        # A rejected build has no individual results. An environment loss must stay unmeasured.
        def rejected(job):
            path = store.result_dir(job) / 'grade/grading_result.json'
            return path.is_file() and (read_json(path).get('metrics') or {}).get('outcome') == 'submission_error'
        if not report['cases'] and all(map(rejected, jobs)):
            return dict(suite=record['id'], invalid='提交检查未通过', status='invalid_submission', score=0.)
        raise RuntimeError(f'{record["id"]}: incomplete suite, no score')
    return dict(suite=record['id'], submission=submission, groups=report['groups'],
                **rate_record(report['cases'], load_anchors()))


if __name__ == '__main__':
    anchors = load_anchors()
    write_json(ADDON / 'paired-controls.json', anchors)
    for arm, records in anchors.items():
        rows = [{'case_id': key, 'success': value} for key, value in records.items()]
        print(arm, json.dumps(rate_record(rows, anchors)))
