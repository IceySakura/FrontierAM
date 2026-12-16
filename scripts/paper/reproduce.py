"""Rebuild the experiment ranking and TTS statistics from the public CSVs alone (Python 3.10+)."""
import argparse
import bisect
import collections
import csv
import json
import math
import statistics
from pathlib import Path


def rows(folder, name):
    with (folder / f'{name}.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def mapped(task, e, u, w):
    if task.startswith('conic'):
        if e <= u:
            return 0.
        return 50*(e-u)/(w-u) if e <= w else 50 + 50*(e-w)/(1-w)
    if task.startswith('blackbox-cubature'):
        return 50+25*e if e >= 0 else max(0., 50*(e-u)/-u)
    if task.startswith('galaxy-gravity'):
        if e < w:
            return min(100., 50 + 50*math.log(w/e)/math.log(w/1e-15))
        return max(0., 50*math.log(u/e)/math.log(u/w))
    return max(0., 50*(u-e)/(u-w)) if e >= w else 100-50*e/w


def tts(cell, tests):
    # TTS is time of submission, not of feedback. A measured zero replaces an earlier positive value.
    times = [0.]
    scores = [0.]
    for row in sorted(tests, key=lambda r: float(r['requested_at_seconds'])):
        if row['actual_score']:
            times.append(float(row['requested_at_seconds']))
            scores.append(float(row['actual_score']))

    def at(second):
        if second >= float(cell['seconds']):
            return float(cell['score'])
        return scores[bisect.bisect_right(times, second)-1]

    return {'auarc': statistics.fmean(at(t) for t in range(0, 14400, 15)),
            **{f'at_{m}': at(m * 60) for m in (60, 120, 180, 240)}}


def compare(a, b, label, tolerance=1e-8):
    if not math.isclose(a, float(b), abs_tol=tolerance):
        raise ValueError(f'{label}: reconstructed {a}, reported {b}')


def reproduce(folder):
    snapshots = collections.defaultdict(list)
    for row in rows(folder, 'snapshots'):
        snapshots[row['run']].append(row)
    exponential = collections.defaultdict(list)
    for row in rows(folder, 'exponential'):
        exponential[row['run']].append(row)
    summary = collections.defaultdict(list)
    measured = rows(folder, 'experiment')
    task_count = len({c['task'] for c in measured})
    for c in measured:
        run = c['run']
        if c['status'] in ('invalid_submission', 'submission_failure'):
            score = 0.
        elif c['task'].startswith('exponential'):
            ratios = exponential[run]
            compare(sum(float(t['weight']) for t in ratios), 1., run)
            score = sum(float(t['weight'])*100/(1+float(t['relative_time']))
                        for t in ratios if t['valid'] == 'True')
        else:
            score = mapped(c['task'], float(c['metric']), float(c['U']), float(c['W']))
        compare(score, c['score'], run, .000501)   # experiment cells are published at three decimals
        extra = tts(c, snapshots[run]) if c['setting'] == 'iterative' else {}
        summary[c['setting'], c['model']].append({'final': float(c['score']), **extra})
    averages = {r['model']: r for r in rows(folder, 'averages')}
    output = {}
    for (mode, model), panel in summary.items():
        if len(panel) != task_count:
            raise ValueError(f'{mode}/{model}: partial panel')
        avg = {key: statistics.fmean(x[key] for x in panel) for key in panel[0]}
        output.setdefault(mode, {})[model] = avg
        if mode == 'iterative':
            for key, value in avg.items():
                compare(value, averages[model][key], f'{model}/{key}')
    dual = rows(folder, 'dual')
    for c in dual:
        if c['decision'] == 'empty':
            score = 0.
        else:
            p = mapped('dual', float(c['metric']), float(c['U']), float(c['W'])) if c['metric'] else 0.
            compare(p, c['P'], c['run'])
            theory = float(c['V']) * float(c['B'])
            compare(theory, c['T'], c['run'])
            score = float(c['G']) * math.sqrt(p * theory)
        compare(score, c['score'], c['run'])
    return dict(experiment_cells=len(measured), dual_decisions=len(dual), experiment_tasks=task_count,
                snapshots=sum(map(len, snapshots.values())), reference=50, maximum=100, means=output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).resolve().parents[2] / 'results/paper')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    result = reproduce(args.directory)
    if args.summary:
        result.pop('means')
    print(json.dumps(result, indent=2, allow_nan=False))
