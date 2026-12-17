"""Recompute the 66 new experiment cells and their eligible TTS points from the grader records.

Read only by default. --export writes private paper tables, never the live board.
The feedback-era score and the independently calibrated reference comparison
are kept side by side. In particular, changing cubature's rule requires the
paired log errors, not a translation of the old mean gain.
"""
from __future__ import annotations

import argparse
import json
import math
import runpy
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.conic_v4 import score as conic_score
from arena.store import read_json as read, write_json
from scripts.analyze.cubature_feedback_audit import feedback, independent_gain
from scripts.analyze.variant_effects import LINEAR, PAIRED, SUCCESS, linear
from scripts.grade.conic_v4 import load_anchors
from scripts.grade.reference_check import CUBE, FLUOR, OUT as CHECKS, baseline_path
from scripts.paper.export_tables import SCALE, write
from scripts.paper.reproduce import compare, mapped, tts
from scripts.paper.round_status import FORMAL, OUT, TASKS, observe, plan
from scripts.rounds.experiment_batch import SCALE as CURVE_SCRIPT

CONIC = 'conic-v4'
COUNTS = {CONIC: 770, CUBE: 256, FLUOR: 192}
FORMULAS = {CONIC: SUCCESS, CUBE: PAIRED, FLUOR: LINEAR}
INVALID = {'invalid_submission', 'submission_failure'}
DECIDED = {'invalid_submission', 'graded'}


def references(task):
    """One fixed pair for the ongoing round; optionally a second, fully measured pair."""
    if task == CONIC:
        return {'round': load_anchors()}
    base = FORMAL / 'baselines' / task
    active = (base / 'ACTIVE').read_text().strip()
    selected = {'round': active}
    version = 'r3' if task == CUBE else 'r5'
    folder = CHECKS / f'{task}-{version}'
    if (folder / 'scored.json').is_file():
        public, private = (read(folder / f'{split}.json') for split in ('feedback', 'scored'))
        if (private['previous'] == active and private['cases'] == COUNTS[task]
                and all(r['task'] == task and r['reference_version'] == version
                        and r['improved'] and r['margin_pass'] for r in (public, private))):
            selected[version] = private['baseline']
    result = {}
    for key, name in selected.items():
        record = read(base / name / 'baseline.json')
        parts = record['metrics']['parts']
        if (not record['qualified'] or record['task'] != task or
                any(parts[role]['cases'] != COUNTS[task] or parts[role]['status'] != 'ok'
                    or parts[role]['failures'] for role in ('weak', 'strong'))):
            raise ValueError(f'incomplete reference: {task}/{key}')
        if task == CUBE:
            strong = parts['strong']['rows']
            g0 = independent_gain(parts['weak']['rows'], strong)
            if not g0 < 0:
                raise ValueError('MC must be weaker than the cubature reference')
            result[key] = dict(U=g0, W=0., rows=strong)
        else:
            result[key] = dict(U=parts['weak']['raw_error'], W=parts['strong']['raw_error'])
    return result


def recompute(task, ref, record, store, snapshot):
    """One unrounded result. The 260-case conic time series has its own anchors."""
    n = 260 if snapshot and task == CONIC else COUNTS[task]
    if task == CONIC:
        report = read(store / 'suites' / (record['suite'] + '.report.json'))
        rows = report['cases']
        ids = {r['case_id'] for r in rows}
        expected = set(read(SCALE / 'conic-v4-subset.json')) if snapshot else set(ref['strong'])
        if (not report['complete'] or report['submission'] != record['submission'] or ids != expected
                or len(rows) != n or len(ids) != n or any(type(r['success']) is not bool for r in rows)):
            raise ValueError('incomplete or mismatched conic suite')
        p = sum(r['success'] for r in rows) / n
        u, w = (sum(ref[k][i] for i in ids) / n for k in ('weak', 'strong'))
        value = conic_score(p, u, w)
        if value is None:
            raise ValueError('indistinguishable conic controls')
    else:
        part = record['candidate']
        u, w = ref['U'], ref['W']
        if part['status'] != 'ok' or part['cases'] != n or part['failures']:
            raise ValueError(f'incomplete {task} measurement')
        if task == CUBE:
            if part['data'] != 'private' or len(part['rows']) != n:
                raise ValueError('not the private cubature pool')
            p = independent_gain(part['rows'], ref['rows'])
            value = mapped(task, p, u, w)
        else:
            rows = read(store / 'results' / record['id'] / 'grade/candidate/records.json')
            if (part['data'] != 'scored' or len(rows) != n or len({r['case_id'] for r in rows}) != n
                    or not all(math.isfinite(r['nmse']) and r['nmse'] >= 0 for r in rows)):
                raise ValueError('incomplete deconvolution pool')
            p = statistics.fmean(min(1., r['nmse']) for r in rows)
            compare(p, part['raw_error'], record['id'])
            value = linear(p, u, w)
    return dict(metric=p, U=u, W=w, cases=n, mapping=FORMULAS[task], score=value)


def snapshot_record(scale, key, row, test, registry, queue):
    """Read the actual job even if the previous backup predates it."""
    sub = registry.get(key)
    if not sub:
        return None
    store = scale['CURVES']
    meta = read(store / 'submissions' / sub / 'meta.json')
    if (meta['task'], meta['model'], meta['run'], meta['test']) != (
            row['task'], row['model'], row['run'], test):
        raise ValueError(f'{key}: snapshot belongs to a different attempt')
    if meta['status'] == 'invalid_submission':
        return dict(status='invalid_submission', score=0., submission=sub)
    link = queue.get(sub, {})
    if 'suite' in link:
        path = SCALE / 'suite-scores' / (link['suite'] + '.json')
        if not path.is_file():
            return None
        record = dict(read(path), submission=sub, suite=link['suite'])
    elif 'job' in link:
        job = link['job']
        path = store / 'jobs/done' / (job + '.json')
        if not path.is_file():
            return None
        record = read(path)
        if record['submission'] != sub or record['task'] != row['task']:
            raise ValueError(f'{key}: incorrect snapshot job')
        result = store / 'results' / job
        record['candidate'] = read(result / 'grade/metrics.json')['parts']['candidate']
        record['raw_error'] = read(result / 'score.json').get('raw_error')
    else:
        return None
    return record if record.get('score') is not None else None


def measured(cell, record, refs, store, test=None):
    snapshot = test is not None
    task = cell['task']
    status = record.get('status') or cell.get('status')
    if record.get('invalid'):
        status = 'invalid_submission'
    elif (record.get('candidate') or {}).get('status') == 'submission_failure':
        status = 'submission_failure'
    for tag, ref in refs.items():
        if status in INVALID:
            result = dict(mapping='invalid:0', score=0.)
        elif status == 'ok':
            result = recompute(task, ref, record, store, snapshot)
        else:
            raise ValueError(f"{cell['run']}: nonterminal verdict {status}")
        if tag == 'round':
            compare(result['score'], record['score'], cell['run'])
            if status == 'ok':
                compare(result['metric'], record['raw_error'] if snapshot else cell['metric'], cell['run'])
        yield dict(task=task, model=cell['model'], setting=cell['setting'], run=cell['run'],
                   submission=record.get('submission') or cell['submission'], test=test,
                   reference_version=cell['reference_version'] if tag == 'round' else tag,
                   series=tag, status=status, reference=50, maximum=100, **result)


def session(cell, tests, scale, registry, queue, refs, public):
    """Do not interpolate pending tests, carry forward a best score or impute a failed development."""
    task, run = cell['task'], cell['run']
    counters = Counter()
    rows, times = [], []
    if cell['state'] in DECIDED:
        if cell['state'] == 'invalid_submission':
            final = dict(status='invalid_submission', score=0.)
        else:
            family, version = task.rsplit('-', 1)
            folder = f"{cell['model']}-{cell['setting']}-{cell['attempt']}"
            final = read(ROOT / 'tasks' / family / 'solutions/v6.3' / version / folder / 'score.json')
        rows.extend(measured(cell, final, refs, FORMAL))
        counters['decided'] += 1
        counters['invalid'] += int(rows[0]['status'] in INVALID)
    if cell['setting'] != 'iterative':
        if tests:
            raise ValueError(f'{run}: single attempt received tests')
        return counters, rows, times
    inventory = scale['snapshot_rows'](task, task, cell, run, None)
    events = {t['n']: t for t in tests}
    if len(events) != len(tests) or len(inventory) != len(tests) + 1:
        raise ValueError(f'{run}: inconsistent test history')
    for item in inventory:
        if item.get('final'):
            continue
        counters['tests'] += 1
        number = item['test']
        if task == CUBE:
            verdict = feedback(events[number], run, cell['seconds'], public, task)
            counters['feedback_' + verdict['status']] += 1
            if verdict['status'] == 'mismatch':
                raise ValueError(f'{run}: test {number} feedback differs from paired errors')
        if task in scale['CHECKPOINT_TASKS'] and not item['checkpoint']:
            continue
        if not item['archive_present'] and item['public_status'] == 'invalid_submission':
            counters['no_source_invalid'] += 1
            continue
        counters['required'] += 1
        record = snapshot_record(scale, scale['key'](item), cell, number, registry, queue)
        if record is None:
            continue
        counters['measured'] += 1
        for result in measured(cell, record, refs, scale['CURVES'], number):
            rows.append(dict(result, requested_at_seconds=item['t_s']))
    if counters['decided'] and counters['measured'] == counters['required']:
        for final in [r for r in rows if r['test'] is None]:
            points = [dict(actual_score=str(r['score']), requested_at_seconds=r['requested_at_seconds'])
                      for r in rows if r['series'] == final['series'] and r['test'] is not None]
            # The board holds the rounded formal cell, not the last test, after the attempt ends.
            end = dict(score=round(final['score'], 3), seconds=cell['seconds'])
            times.append(dict(**final, tests=len(tests), measured=len(points), **tts(end, points)))
        counters['timelines'] += 1
    return counters, rows, times


def audit(export=False):
    scale = runpy.run_path(str(CURVE_SCRIPT))
    registry, queue = (read(SCALE / f'{name}.json') for name in ('registry', 'queued'))
    public = read(baseline_path(CUBE))
    anchors = {t: references(t) for t in TASKS}
    summary = {t: Counter(planned=0, decided=0, required=0, measured=0, timelines=0) for t in TASKS}
    rows, times = [], []
    for entry in plan():
        if entry[0] != 'new_version':
            continue
        cell, tests = observe(*entry)
        task = cell['task']
        summary[task][cell['state']] += 1
        if cell['state'] not in DECIDED | {'frozen'}:
            continue
        counts, results, curves = session(cell, tests, scale, registry, queue, anchors[task], public)
        summary[task].update(counts)
        rows.extend(results)
        times.extend(curves)
    complete = all(c['decided'] == 22 and c['timelines'] == 11
                   and c['required'] == c['measured'] for c in summary.values())
    report = dict(complete=complete, tasks=summary, reference=50, maximum=100)
    if export:
        write('verified.csv', rows, OUT)
        write('tts.csv', times, OUT)
        if complete:
            from scripts.analyze.experiment_comparison import compare_round
            write_json(OUT / 'comparison.json', compare_round(rows, anchors))
        write_json(OUT / 'coverage.json', report)
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--export', action='store_true')
    ap.add_argument('--require-complete', action='store_true')
    args = ap.parse_args()
    report = audit(args.export)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_complete and not report['complete']:
        raise SystemExit(2)
