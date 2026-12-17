"""Compare independently developed versions only when all 11 models on both settings are accounted for.

This is a descriptive comparison of two developments, not a replay of one program on two pools.
Both the original and the new human reference are reported; no outcome selects cases or a reference.
"""
import statistics

from arena.store import Store, read_json
from scripts.analyze.variant_effects import (BOOTSTRAPS, FORMAL, before_losses, cube_errors, gain_scores,
                                             separated, spread)
from scripts.grade.experiment_panel import MODELS, ROOT, SETTINGS, old_score, panel
from scripts.paper.reproduce import compare
from scripts.seal.experiment_variants import PLANS


def summarize(cells, layers):
    """Pair on models for spread, and on test cases within each version for the intervals."""
    report = {}
    for setting in SETTINGS:
        keys = [f'{model}-{setting}' for model in MODELS]
        valid = [k for k in keys if all(cells[k][a] is not None for a in ('base', 'new'))]
        leaders = sorted(valid, key=lambda k: -cells[k]['base']['score'])[:3]
        result = {}
        for name in ('base', 'new'):
            all_valid = [cells[k][name] for k in keys if cells[k][name] is not None]
            paired = [cells[k][name]['score'] for k in valid]
            stats = dict(invalid=len(keys)-len(all_valid),
                         valid_at_floor=sum(item['score'] == 0 for item in all_valid),
                         above_reference=sum(item['score'] > 50 for item in all_valid),
                         paired=spread(paired) if paired else None)
            if layers and len(valid) >= 2:
                size = min(map(len, layers.values()))
                for label, models in (('all', valid), ('original_top3', leaders)):
                    matrix = {k: cells[k][name]['observations'] for k in models}
                    full = separated(matrix, layers[name])
                    equal = full if size == len(layers[name]) else separated(matrix, layers[name], size)
                    stats[label] = dict(full=full, matched=dict(size=size, **equal))
            result[name] = stats
        report[setting] = result
    return report


def series_comparison(task, series, finals, ref):
    family, version = task.rsplit('-', 1)
    old_task = f'{family}-{PLANS[family][0]}'
    selected = [r for r in finals if r['task'] == task and r['series'] == series]
    indexed = {f"{r['model']}-{r['setting']}": r for r in selected}
    if len(selected) != 22 or set(indexed) != {f'{m}-{s}' for m in MODELS for s in SETTINGS}:
        raise ValueError(f'{task}/{series}: need exactly 22 distinct finals')
    refs = {}
    if family == 'blackbox-cubature':
        base = Store(FORMAL).active_baseline(old_task)['metrics']['parts']['strong']
        refs = {'base': cube_errors(base), 'new': cube_errors(ref)}
    layers, cells = {}, {}

    def observations(record, name):
        if not record or record.get('invalid'):
            return None
        if family == 'conic':
            if not record['complete'] or record['cases'] != (650 if name == 'base' else 770):
                raise ValueError('incomplete conic measurement')
            return dict(score=record['score'])
        values, strata = before_losses(family, record)
        if values is None:
            return None
        if layers.setdefault(name, strata) != strata:
            raise ValueError(f'{task}: programs were not measured on the same pool')
        if refs:
            values = gain_scores(values, refs[name])
        return dict(observations=values, score=record['score'])

    for key, _, original in panel(family):
        base = observations(old_score(family, original), 'base')
        row = indexed[key]
        new = None
        if row['status'] == 'ok':
            path = ROOT / 'tasks' / family / 'solutions/v6.3' / version / (key + '-1') / 'score.json'
            record = read_json(path)
            if record['submission'] != row['submission']:
                raise ValueError(f'{task}: wrong frozen program')
            new = observations(record, 'new')
            if family != 'conic':
                compare(statistics.fmean(new['observations'].values()), row['metric'], key)
            new['score'] = row['score']
        cells[key] = dict(base=base, new=new)
    return dict(old_task=old_task, task=task, series=series, settings=summarize(cells, layers))


def compare_round(rows, anchors):
    finals = [row for row in rows if row['test'] is None]
    data = [series_comparison(task, series, finals, ref)
            for task, refs in anchors.items() for series, ref in refs.items()]
    return dict(scope='independent developments; case uncertainty conditional on the two submitted programs',
                scores='verified.csv (new); results/paper/experiment.csv (incumbents)',
                reference=50, maximum=100, bootstrap_draws=BOOTSTRAPS, seed=20261216, comparisons=data)
