"""Descriptive statistics from public tables alone. No inference about repeated model draws."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

TABLES = Path(__file__).resolve().parents[2] / 'results/paper'
INVALID = ('invalid_submission', 'submission_failure')


def rows(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def describe(cells):
    valid = [float(c.get('score_unrounded') or c['score']) for c in cells if c['status'] not in INVALID]
    full = [float(c['score']) for c in cells]
    costs = [float(c['observed_cost_usd']) for c in cells if c['observed_cost_usd']]
    quartiles = statistics.quantiles(valid, method='inclusive') if len(valid) > 1 else None
    return dict(n=len(full), invalid=len(full) - len(valid), valid_at_floor=valid.count(0.),
                above_reference=sum(s > 50 for s in valid), reference=50, maximum=100,
                mean_score=statistics.fmean(full), median_score=statistics.median(full),
                valid_iqr=quartiles[2] - quartiles[0] if quartiles else None,
                minutes=statistics.fmean(float(c['seconds']) for c in cells) / 60,
                tests=sum(int(c['tests']) for c in cells), priced=len(costs),
                fully_observed=sum(c['coverage'] == 'observed' for c in cells),
                observed_usd=math.fsum(costs) if costs else None,
                feedback_caveats=sum(c['feedback_caveat'] == 'True' for c in cells))


def rank(values, model):
    # Rank rounded board cells by exact sums; tied sums get the same rank.
    return 1 + sum(v > values[model] for v in values.values())


def summarize(folder):
    cells, histories = {}, defaultdict(list)
    for r in rows(folder / 'experiment.csv'):
        key = r['setting'], r['model'], r['task']
        if key in cells or not r['score']:
            raise ValueError(f'duplicate or unmeasured cell: {key}')
        cells[key] = r
    for test in rows(folder / 'snapshots.csv'):
        if test['kind'] == 'experiment' and test['actual_score']:
            histories[test['run']].append((float(test['requested_at_seconds']), float(test['actual_score'])))
    models = sorted({k[1] for k in cells})
    tasks = sorted({k[2] for k in cells})
    if len(tasks) < 2 or len(cells) != 2 * len(models) * len(tasks):
        raise ValueError('a complete two-setting panel is required')
    by_model, by_task, pairs = [], [], []
    for mode in ('single', 'iterative'):
        scores = {(m, t): round(1000 * float(cells[mode, m, t]['score'])) for m in models for t in tasks}
        total = {m: sum(scores[m, t] for t in tasks) for m in models}
        for model in models:
            data = describe([cells[mode, model, t] for t in tasks])
            omitted = [rank({m: total[m] - scores[m, t] for m in models}, model) for t in tasks]
            by_model.append(dict(setting=mode, model=model, **data, rank=rank(total, model),
                                 best_rank_without_one_task=min(omitted), worst_rank_without_one_task=max(omitted)))
        for task in tasks:
            records = [cells[mode, m, task] for m in models]
            by_task.append(dict(setting=mode, task=task, reference_version=records[0].get('reference_version'),
                                **describe(records)))
    for model in models:
        for task in tasks:
            a, b = (cells[mode, model, task] for mode in ('single', 'iterative'))
            tests = [v for _, v in sorted(histories[b['run']], key=lambda item: item[0])]
            pairs.append(dict(task=task, model=model, single_run=a['run'], iterative_run=b['run'],
                              single_score=a['score'], iterative_score=b['score'],
                              delta=round(float(b['score']) - float(a['score']), 3),
                              both_valid=a['status'] not in INVALID and b['status'] not in INVALID,
                              single_seconds=a['seconds'], iterative_seconds=b['seconds'],
                              single_usd=a['observed_cost_usd'], iterative_usd=b['observed_cost_usd'],
                              requested=int(b['tests']), measured=len(tests),
                              downward_steps=sum(y < x for x, y in zip(tests, tests[1:])) if len(tests) > 1 else None,
                              best_measured_test=max(tests, default=None),
                              feedback_caveat=b['feedback_caveat']))
    return {'models': by_model, 'tasks': by_task, 'paired_settings': pairs}


def export(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    stats = summarize(folder)
    for name, records in stats.items():
        with (out / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    return {name: len(records) for name, records in stats.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, default=TABLES)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.folder, args.out)))
