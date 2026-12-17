"""Reconcile v4 feedback, private scores and curves with the measured per-case log errors, without changing any run.

Use the internal store only. Output contains aggregate scores and attempt labels, never individual hidden cases.
PYTHONPATH=. nexus/.venv/bin/python scripts/analyze/cubature_feedback_audit.py
Add --repairs to check the two fresh attempts against their own jobs before switching the board.
"""
import argparse
import collections
import json
import math
import re
import statistics

from arena.tasks import TASKS
from arena.operator_drivers.blackbox_cubature import paired_result
from arena.public_v63 import _cubature, cubature_score
from scripts.grade.experiment_panel import ROOT, old_score, panel, read

TASK = 'blackbox-cubature-v4'
PUBLIC = ROOT / 'var/stores/store-public-v63'
STORE = ROOT / 'var/stores/store-v63'
CURVES = ROOT / 'var/raw/scale-curves'
FORMULA = 'G>=0: 50+25*G; G<0: max(0,50*(G-G0)/(-G0)); invalid: 0; infrastructure: unmeasured'


def independent_gain(rows, strong):
    """Group before averaging. Do not call the adapter being checked here."""
    def errors(part):
        values = {}
        for r in part:
            if r['ok'] is not True or not math.isfinite(r['log10_rel_error']):
                raise ValueError('invalid case in a nominally successful measurement')
            values[(r['dimension'], r['id'])] = min(0., max(-15., r['log10_rel_error']))
        if len(values) != len(part) or {k[0] for k in values} != {2, 3, 5, 8}:
            raise ValueError('missing or duplicate measurements')
        return values

    ref, candidate = errors(strong), errors(rows)
    if set(ref) != set(candidate):
        raise ValueError('case universes differ')
    dims = collections.defaultdict(list)
    for key in ref:
        dims[key[0]].append(min(2., max(-2., ref[key] - candidate[key])))
    return statistics.fmean(statistics.fmean(v) for v in dims.values())


def check(part, anchors, score):
    if part['status'] == 'submission_failure':
        if score != 0:
            raise ValueError('failed v4 submission did not score 0')
        return 'invalid_submission'
    if part['status'] != 'ok' or part['cases'] != 256 or score is None:
        raise ValueError('incomplete private measurement')
    result = paired_result(part['rows'], anchors['weak']['rows'], anchors['strong']['rows'], TASKS[TASK].guard)
    expected = independent_gain(part['rows'], anchors['strong']['rows'])
    if not (math.isclose(expected, result['raw_error'], abs_tol=1e-10)
            and math.isclose(result['score'], score, abs_tol=1e-9)):
        raise ValueError('private score drift')
    return 'matched'


def feedback(test, run, end, baseline, task=TASK):
    shown = test.get('score')
    if shown is None:
        return {'status': 'unmeasured'}
    root = STORE / 'dev-runs' / run / 'evaluations' / f'test-{test["n"]:02d}'
    if test.get('status') == 'invalid_submission' and shown == 0:
        report = read(root / 'report/report.json')
        if report.get('status') == 'invalid_submission' and report.get('score') == 0:
            return {'status': 'invalid_submission'}
    match = re.search(r'"job": "(job-[^"]+)"', (root / 'public-eval.log').read_text())
    if match is None:
        raise ValueError(f'{run}: missing feedback job')
    grade = PUBLIC / 'results' / match[1] / 'grade'
    part = read(grade / 'metrics.json')['parts']['candidate']
    if part['data'] != 'public' or part['status'] not in ('ok', 'submission_failure'):
        raise ValueError(f'{run}: wrong split or missing measurements')
    actual = cubature_score(task, _cubature(grade / 'candidate'), baseline['weak'], baseline['strong'])
    if part['status'] == 'submission_failure':
        if actual != 0. or shown != 0.:
            raise ValueError(f'{run}: inconsistent failure verdict')
        return {'status': 'invalid_submission'}
    if part['cases'] != 128:
        raise ValueError(f'{run}: not all feedback cases measured')
    def ref(key):
        return [dict(r, ok=r['status'] == 'passed') for r in baseline[key]]

    gain = independent_gain(part['rows'], ref('strong'))
    g0 = independent_gain(ref('weak'), ref('strong'))
    expected = 50 + 25 * gain if gain >= 0 else max(0., 50 * (gain - g0) / -g0)
    if actual is None or not math.isclose(actual, expected, abs_tol=1e-9):
        raise ValueError(f'{run}: feedback still differs from paired-gain definition')
    return {'status': 'matched' if abs(actual - shown) < 1e-6 else 'mismatch',
            'test': test['n'], 'before_end': test['finished_at_seconds'] <= end,
            'shown': shown, 'G': gain, 'G0': g0, 'formula': FORMULA, 'corrected': actual}


def audit():
    public = read(PUBLIC / f'public-baselines/{TASK}.json')
    base = STORE / 'baselines' / TASK
    anchors = read(base / (base / 'ACTIVE').read_text().strip() / 'baseline.json')['metrics']['parts']
    scores = read(CURVES / 'scores.json')
    queue, registry = read(CURVES / 'queued.json'), read(CURVES / 'registry.json')
    counts = {k: collections.Counter() for k in ('final', 'feedback', 'private_snapshots')}
    mismatches = []
    for label, _, row in panel('blackbox-cubature'):
        old = old_score('blackbox-cubature', row)
        counts['final'][check(old['candidate'], anchors, old['score'])] += 1
        if row['setting'] != '迭代':
            continue
        run = read(STORE / 'submissions' / row['submission'] / 'meta.json')['dev_run']
        result = read(STORE / 'dev-runs' / run / 'develop_result.json')
        for t in result['evaluations']:
            if t['kind'] != 'test':
                continue
            f = feedback(t, run, result['development_seconds'], public)
            counts['feedback'][f['status']] += 1
            if f['status'] == 'mismatch':
                mismatches.append({'label': label, 'attempt': row['attempt'], **f})
            key = f'{run}/test-{t["n"]:02d}'
            if key not in registry:
                counts['private_snapshots']['no_archive'] += 1
                continue
            entry = scores[key]
            if entry['status'] == 'invalid_submission' and entry['score'] == 0:
                counts['private_snapshots']['invalid_submission'] += 1
                continue
            job = queue[registry[key]]['job']
            part = read(ROOT / 'var/stores/store-curves/results' / job / 'grade/metrics.json')['parts']['candidate']
            if part['data'] != 'private':
                raise ValueError(f'{key}: snapshot is not private')
            counts['private_snapshots'][check(part, anchors, entry['score'])] += 1
    return {**counts, 'mismatches': mismatches, 'reference': 50, 'maximum': 100}


def repairs():
    """Audit the replacements without depending on the old board or its cached curve export."""
    from scripts.paper.round_status import observe, plan

    curves = ROOT / 'var/stores/store-curves'
    public = read(PUBLIC / f'public-baselines/{TASK}.json')
    base = STORE / 'baselines' / TASK
    anchors = read(base / (base / 'ACTIVE').read_text().strip() / 'baseline.json')['metrics']['parts']
    queue, registry = read(CURVES / 'queued.json'), read(CURVES / 'registry.json')
    g0 = independent_gain(anchors['weak']['rows'], anchors['strong']['rows'])
    report = {}
    for entry in plan():
        if entry[0] != 'feedback_repair':
            continue
        row, tests = observe(*entry)
        model, run = row['model'], row['run']
        if (row['task'], row['setting'], row['attempt'], row['state']) != (TASK, 'iterative', 2, 'graded'):
            raise ValueError(f'{model}: expected a measured replacement')
        folder = ROOT / 'tasks/blackbox-cubature/solutions/v6.3/v4' / f'{model}-iterative-2'
        score = read(folder / 'score.json')
        if score['submission'] != row['submission'] or score['candidate']['data'] != 'private':
            raise ValueError('mismatched private final')
        final = check(score['candidate'], anchors, score['score'])
        stats = collections.Counter()
        for t in tests:
            item = feedback(t, run, row['seconds'], public)
            stats['feedback_' + item['status']] += 1
            if item.get('before_end'):
                stats['feedback_before_end'] += 1
            key = f'{run}/test-{t["n"]:02d}'
            sub = registry.get(key)
            if not sub:
                stats['missing_archive'] += 1
                continue
            meta = read(curves / 'submissions' / sub / 'meta.json')
            if (meta['task'], meta['run'], meta['model'], meta['test']) != (TASK, run, model, t['n']):
                raise ValueError(f'{key}: different snapshot')
            if meta['status'] == 'invalid_submission':
                stats['private_invalid_submission'] += 1
                continue
            job = queue.get(sub, {}).get('job')
            if not job or not (curves / 'jobs/done' / f'{job}.json').is_file():
                stats['unmeasured_or_pending'] += 1
                continue
            result = curves / 'results' / job
            record = read(curves / 'jobs/done' / f'{job}.json')
            part = read(result / 'grade/metrics.json')['parts']['candidate']
            if record['submission'] != sub or part['data'] != 'private':
                raise ValueError(f'{key}: different job or split')
            stats['private_' + check(part, anchors, record['score'])] += 1
        ready = (len(tests) > 0 and not stats['feedback_mismatch'] and stats['feedback_before_end'] > 0
                 and stats['private_matched'] + stats['private_invalid_submission'] == len(tests))
        report[model] = dict(attempt=2, final=final, seconds=row['seconds'], tests=len(tests), **stats,
                             G=row['metric'], G0=g0, mapping=FORMULA, score=row['score'], ready=ready)
    return dict(repairs=report, ready=len(report) == 2 and all(r['ready'] for r in report.values()),
                reference=50, maximum=100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repairs', action='store_true')
    args = parser.parse_args()
    result = repairs() if args.repairs else audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.repairs and not result['ready']:
        raise SystemExit(2)
