"""Private progress table for the three new versions, two feedback repairs and ten Flash trials.

Only read the benchmark's start/finish events and frozen scores. Do not select a
best attempt, start a model, run a submission or change the published panel.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper.export_tables import PRIVATE, REFERENCES, SCALE, conditions, measurements, read, write
from scripts.rounds.experiment_batch import FORMAL, PUBLISH, RERUNS, TAGS, TASKS, panel

OUT = PRIVATE / 'rounds'
TRIAL = 'deepseek-flash'


def plan():
    for task in TASKS:
        for model, setting in panel(task):
            yield 'new_version', task, model, setting, 1
    for model in ('minimax-m4', 'glm-5.4'):
        yield 'feedback_repair', 'blackbox-cubature-v4', model, 'iterative', 2
    for task in REFERENCES:
        if task not in TASKS:
            yield 'single_trial', task, TRIAL, 'single', 1


def events(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.endswith('\n') or not line.startswith('{') or 'develop_' not in line:
                    continue
                record = json.loads(line)
                if record.get('event') in ('develop_started', 'develop_finished'):
                    yield record


def observe(kind, task, model, setting, attempt):
    tag = 'dsflash' if model == TRIAL else TAGS[model]
    log = RERUNS / f'v63-{tag}-{setting}-{task}-{attempt}.log'
    name = f'{model}-{setting}-{attempt}'
    folder = Path(PUBLISH['SUBFOLDER'].get(task, '')) / name
    family = ROOT / 'tasks' / PUBLISH['TASKS'][task]
    path = family / 'solutions/v6.3' / folder / 'score.json'
    row = dict(kind=kind, task=task, reference_version=REFERENCES[task], model=model, setting=setting,
               attempt=attempt, state='requested' if log.exists() else 'planned', reference=50, maximum=100)
    records = list(events(log))
    if not records:
        return row, []
    start, end = records[0], records[-1]
    if (start['event'], start['task'], start['model']) != ('develop_started', task, model):
        raise ValueError(f'unexpected attempt in {log.name}')
    run = start['run']
    row.update(run=run, state='started')
    if end['event'] != 'develop_finished':
        if (FORMAL / 'dev-runs' / run / 'CANCELLED.json').is_file():
            row.update(state='cancelled', stop='cancelled', raw='unmeasured')
        return row, []
    if end['run'] != run:
        raise ValueError(f'inconsistent run in {log.name}')
    dev = read(FORMAL / 'dev-runs' / run / 'develop_result.json')
    if (dev['protocol'], dev['setting']) != ('v6.3', setting):
        raise ValueError(f'unexpected protocol: {run}')
    tests = [t for t in dev.get('evaluations', []) if t['kind'] == 'test']
    row.update(state=end['status'], submission=end.get('submission'), seconds=dev['development_seconds'],
               stop=dev.get('agent_stop_reason'), tests=len(tests))
    if end['status'] == 'invalid_submission':
        row.update(raw='no valid submission', mapping='invalid:0', score=0.)
    elif end['status'] == 'frozen' and path.is_file():
        source = read(path)
        suite = source.get('suite') or source.get('candidate_suite')
        sub = read(FORMAL / 'suites' / f'{suite}.json')['submission'] if suite else source.get('submission')
        if sub is not None and sub != end['submission']:
            raise ValueError(f'wrong graded submission: {run}')
        if source.get('score') is None:
            row.update(state='unmeasured')
        else:
            metadata = dict(row, folder=str(folder), store='var/stores/store-v63')
            values = measurements(family, task, metadata, setting)
            if source.get('invalid') or values['status'] in ('invalid_submission', 'submission_failure'):
                raw, mapping = 'invalid submission', 'invalid:0'
            else:
                raw, mapping = PUBLISH['cell'](task, source)
            row.update(values, state='graded', raw=raw, mapping=mapping, score=source['score'])
    return row, tests


def export():
    scores = read(SCALE / 'scores.json')
    runs, snapshots = [], []
    for entry in plan():
        row, tests = observe(*entry)
        runs.append(row)
        for event in tests:
            key = f"{row['run']}/test-{event['n']:02d}"
            result = scores.get(key, {})
            snapshots.append(dict(run=row['run'], task=row['task'], model=row['model'], test=event['n'],
                                  requested_s=event.get('requested_at_seconds'), finished_s=event.get('finished_at_seconds'),
                                  public_status=event.get('status'), public_score=event.get('score'),
                                  private_status=result.get('status'), private_score=result.get('score'),
                                  private_submission=result.get('submission'), metric=result.get('raw_error')))
    write('attempts.csv', runs, OUT)
    write('snapshots.csv', snapshots, OUT)
    write('conditions.csv', conditions((r for r in runs if r.get('run')), private=True), OUT)
    return {group: dict(Counter(r['state'] for r in runs if r['kind'] == group))
            for group in sorted({r['kind'] for r in runs})}


if __name__ == '__main__':
    print(json.dumps(export(), ensure_ascii=False))
