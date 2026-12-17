"""Export the paper's public data tables and stage the associated private working tables.

Run on the evaluator host. Readers only need the committed CSVs and reproduce.py.
No model prompts, provider payloads, hidden inputs, or per-case answers are exported here.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper import summary_stats
from scripts.site.board_stats import HIDDEN, experiment_tasks
from scripts.site.dual_ten import entries

PUBLIC = ROOT / 'results/paper'
PRIVATE = ROOT / 'var/paper/statistics'
SCALE = ROOT / 'var/raw/scale-curves'
TTS = ROOT / 'var/raw/tts'
COST = TTS / 'cost'
SETTING = {'单轮': 'single', '迭代': 'iterative'}
LINEAR = 'E>=U:0; W<=E<U:50*(U-E)/(U-W); E<W:100-50*E/W'
REFERENCES = {
    'conic': 'Clarabel 0.11.1 / HiGHS, v3',
    'conic-v4': 'Clarabel 0.11.1 / HiGHS, v4',
    'galaxy-gravity-v4': 'r5 FMM',
    'species-tree-v3': 'TREE-QMC 3.0.4 weighted',
    'ihvp-sequence-v4': 'r1 L-BFGS-PCG',
    'polarization-demosaicking-v3': ('r4 directional residual' if '/references/r4/source' in json.loads(
        (ROOT / 'tasks/polarization-demosaicking/versions/v3/task.json').read_text())['references']['strong']
        else 'r3 LEIC'),
    'trajectory-covariance-v2': ('r3 Poisson projection' if '/references/r3/poisson' in json.loads(
        (ROOT / 'tasks/trajectory-covariance/versions/v2/task.json').read_text())['references']['strong']
        else 'r2 AIC-PSD'),
    'blackbox-cubature-v4': 'v4-r2 Gauss / kernel',
    'blackbox-cubature-v6': 'v4-r2 Gauss / kernel',
    'fluorescence-deconvolution-v2': 'r4 MoDL-USRNet-3D',
    'fluorescence-deconvolution-v3': 'r4-fast MoDL-USRNet-3D',
    'continuum-estimation-v2': 'r4 probabilistic Richardson',
    'exponential-v3': ('r4 virtual best (10)' if (ROOT / 'tasks/exponential/references/r4/private-measurement.json').is_file()
                       else 'r3 virtual best (9)'),
}
USAGE = ('observed_cost_usd', 'coverage', 'price_as_of', 'responses', 'reported', 'prompt_tokens',
         'uncached_tokens', 'read_tokens', 'write_tokens', 'output_tokens', 'reasoning_tokens',
         'missing_usage', 'rate_limited', 'other_errors', 'unanswered', 'in_flight')


def read(path):
    return json.loads(path.read_text())


def write(name, rows, root=PUBLIC):
    rows = list(rows)
    if not rows:
        return 0
    dest = root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def conditions(cells, *, private=False):
    """Only frozen protocol fields. A missing route limit is not an unlimited one."""
    for cell in cells:
        store = cell.get('store') or ('store-dual-ten' if 'P' in cell else 'store-v63')
        run = cell['run']
        path = ROOT / 'var/stores' / store / 'dev-runs' / run / 'v6_conditions.json'
        if not path.is_file():
            if private:
                continue
            raise ValueError(f'missing experiment conditions: {run}')
        data = read(path)
        route = data.get('route') or {}
        fields = {k: cell.get(k) for k in ('task', 'model', 'setting', 'run')}
        fields.update(harness=data.get('harness'), dialect=route.get('dialect'), effort=route.get('effort'),
                      context_window=route.get('context_window'), max_output=route.get('max_output'),
                      development_limit_s=data.get('development_seconds'), memory_bytes=data.get('memory_bytes'),
                      feedback_limit_s=data.get('test_cap_seconds'), upstream_stream=data.get('upstream_stream'),
                      builtin_count=len(data['builtin_tools']) if isinstance(data.get('builtin_tools'), list) else None)
        if private:
            fields.update(store=store, protocol=data.get('protocol'))
            for name, val in [('image', data.get('image')), ('provider', route.get('provider'))]:
                if isinstance(val, str) and re.fullmatch(r'[\w.:-]{1,100}', val):
                    fields[name] = val
        yield fields


def measurements(root, task, row, setting):
    folder = row.get('folder') or f"{row['model']}-{setting}-{row['attempt']}"
    path = root / 'solutions/v6.3' / folder / 'score.json'
    if not path.exists():
        if row['score'] == 0 and row['raw'].startswith('无效提交'):
            return {'status': 'invalid_submission'}
        raise ValueError(f'no measurement for {path}')
    score = read(path)
    candidate = score.get('candidate') or {}
    raw = candidate.get('raw_error')
    status = candidate.get('status', score.get('status', 'ok'))
    anchors = score.get('anchors', {})
    count = candidate.get('expected_cases', candidate.get('cases'))
    if task.startswith('conic'):
        raw, count = score.get('p'), score.get('cases')
        anchors = dict(weak=score.get('p0'), strong=score.get('p_B'))
    elif task.startswith('exponential'):
        raw, count = score.get('relative_time'), score.get('scored_cases')
        anchors = dict(weak=None, strong=1)
    elif task.startswith('galaxy-gravity'):
        raw, count = score.get('per_group_raw_error'), len(score.get('per_group_cells', {}))
        if score.get('failed_cells'):
            status = 'partial_group_failure' if len(score['failed_cells']) < count else 'submission_failure'
    if 'weak' in score:
        anchors = {k: score[k]['raw_error'] for k in ('weak', 'strong')}
    if 'id' in score or (task == 'blackbox-cubature-v6' and score.get('rescored')):
        # A merged private suite has a candidate_suite and no single grading job.
        if task.startswith('blackbox-cubature'):
            detail = score.get('rescored')
            if not detail:
                result = ROOT / row['store'] / 'results' / score['id'] / 'score.json'
                detail = read(result) if result.exists() else {}
            raw = detail.get('raw_error')
            anchors = dict(weak=detail.get('anchors', {}).get('weak'), strong=0)
        else:
            base = ROOT / row['store'] / 'baselines' / task
            parts = read(base / (base / 'ACTIVE').read_text().strip() / 'baseline.json')['metrics']['parts']
            anchors = {k: parts[k]['raw_error'] for k in ('weak', 'strong')}
    return dict(status=status, metric=raw, U=anchors.get('weak'), W=anchors.get('strong'), cases=count,
                successes=score.get('successes', score.get('valid_scored_cases')), score_unrounded=score.get('score'))


def experiments():
    tasks = sorted(experiment_tasks([read(p) for p in ROOT.glob('tasks/*/meta.json')]), key=lambda t: t['order'])
    for t in tasks:
        if not t.get('result_groups'):
            continue
        group = t['result_groups'][0]
        task = f"{t['name']}-{group['version']}"
        task = 'conic' if task == 'conic-v3' else task
        for row in group['results']:
            if row['model'] in HIDDEN or row.get('score') is None:
                continue
            setting = SETTING[row['setting']]
            store = ROOT / row['store']
            meta = read(store / 'submissions' / row['submission'] / 'meta.json')
            run = meta['dev_run']
            result = read(store / 'dev-runs' / run / 'develop_result.json')
            yield dict(task=task, version=group['version'], protocol=group['protocol'], setting=setting,
                       reference_version=REFERENCES[task],
                       model=row['model'], attempt=row['attempt'], run=run, submission=row['submission'],
                       **measurements(ROOT / 'tasks' / t['name'], task, row, setting), raw=row['raw'],
                       mapping=row['mapping'], score=row['score'], seconds=result['development_seconds'],
                       stop=result.get('agent_stop_reason'), tests=sum(e['kind'] == 'test' for e in result.get('evaluations', [])),
                       feedback_caveat=bool('误报为 50' in row.get('notes_md', '')))


def suite_score(record, queue):
    suite = queue[record['submission']]['suite']
    return read(SCALE / 'suite-scores' / (suite + '.json'))


def time_ratios(experiment, tests):
    """Sufficient statistics for exponential finals and timed snapshots, without matrix IDs."""
    base = ROOT / 'tasks/exponential'
    cases = read(base / 'versions/v3/data/private/manifest.json')['cases']
    cases = [c for c in cases if c['role'] == 'scored']
    fields = ('precision', 'scenario', 'family', 'mother')
    paths = {c['id']: tuple(c[k] for k in fields) for c in cases}
    children = {}
    for path in paths.values():
        for i, value in enumerate(path):
            children.setdefault(path[:i], set()).add(value)
    sizes = Counter(paths.values())
    scores, queue = read(SCALE / 'scores.json'), read(SCALE / 'queued.json')
    for c in experiment + tests:
        if c['task'] != 'exponential-v3':
            continue
        if 'test' in c:
            if c['private_score'] is None or c['private_status'] != 'ok':
                continue
            score = suite_score(scores[f"{c['run']}/test-{c['test']:02d}"], queue)
        else:
            folder = f"{c['model']}-{c['setting']}-{c['attempt']}"
            score = read(base / 'solutions/v6.3' / folder / 'score.json')
        if not score.get('controls_valid'):
            continue
        for i, (key, path) in enumerate(paths.items()):
            measure = score['case_results'][key]
            weight = 1 / sizes[path]
            for depth in range(len(path)):
                weight /= len(children[path[:depth]])
            yield dict(run=c['run'], test=c.get('test'), case=i, weight=weight, valid=measure['valid'],
                       relative_time=measure['relative_time'] if measure['valid'] else None)


def dual():
    for t in entries(ROOT):
        cal = t['cal']['private']
        for model, r in t['runs'].items():
            if r is None:
                continue
            yield dict(task=t['key'], model=model, version=t['version'], protocol=r['protocol'],
                       scoring=r.get('scoring'), reference_version=t['cal'].get('baseline'),
                       setting=r['setting'], run=r['dev_run'], submission=r['submission'],
                       metric=r['program'].get('raw_error'), U=cal['weak']['raw'], W=cal['strong']['raw'],
                       metric_kind=t['spec']['runner'], mapping='P: ' + LINEAR + '; T=V*B; S=G*sqrt(P*T); empty:0',
                       **{k: r.get(k) for k in ('P', 'B', 'V', 'G', 'T', 'score', 'decision', 'reviewers_agree')},
                       seconds=r['development_seconds'], stop=r['stop'])


def behaviour(experiment):
    """Join counts, not command strings. Do not accidentally join a superseded attempt."""
    source = ROOT / 'var/raw/agent-behavior.json'
    if not source.is_file():
        return
    keys = ('task', 'model', 'setting', 'attempt')
    counts = ('commands', 'failed_commands', 'edits', 'submit_test', 'submit_status', 'submit_final',
              'compile', 'local_check', 'timing', 'read_task', 'tokens_per_s', 'model_share', 'first_test_minute')
    by_cell = {tuple(b[k] for k in keys): b for b in read(source)}
    for cell in experiment:
        b = by_cell.get(tuple(cell[k] for k in keys))
        if b:
            solution = b.get('submission') or {}
            yield {**{k: cell[k] for k in (*keys, 'run', 'submission')}, **{k: b.get(k) for k in counts},
                   **{k: solution.get(k) for k in ('main_language', 'total_lines', 'files')}}


def timelines(experiment, research, costs):
    scores, queue = read(SCALE / 'scores.json'), read(SCALE / 'queued.json')
    anchors = {r['task']: (r['U'], r['W']) for r in experiment if r.get('W') is not None}
    for kind, cells in [('experiment', experiment), ('dual', research)]:
        for cell in cells:
            run = cell['run']
            if cell['setting'] != 'iterative':
                continue
            path = TTS / kind / run / 'timeline.json'
            if not path.exists():
                if kind == 'experiment':
                    raise ValueError(f'missing experiment trajectory: {run}')
                continue
            timeline = read(path)
            for test in timeline['tests']:
                n = test['test']
                cost = costs.get((run, str(n)), {})
                case = scores.get(f'{run}/test-{n:02d}', {}) if kind == 'experiment' else {}
                status = case.get('status') or test.get('private_status')
                weak = strong = None
                if kind == 'experiment' and test.get('private_score') is not None:
                    status = status or 'ok'
                    if case.get('score') != test['private_score']:
                        raise ValueError(f'outdated private timeline: {run}/test-{n:02d}')
                    if cell['task'].startswith('conic') and status == 'ok':
                        # The timed subset has its own two rates, not the final-pool rates.
                        short = suite_score(case, queue)
                        weak, strong = short.get('p0'), short.get('p_B')
                    else:
                        weak, strong = anchors[cell['task']]
                actual = test.get('actual_score')
                identical = kind == 'dual' and test.get('actual_source') == 'identical_final'
                if identical:
                    if test.get('source_sha256') != timeline['final']['source_sha256']:
                        raise ValueError(f'wrong final linked to snapshot: {run}/test-{n:02d}')
                    actual = cell['score']
                yield dict(kind=kind, **{k: cell[k] for k in ('task', 'model', 'run', 'submission')},
                           **{k: test.get(k) for k in ('test', 'requested_at_seconds', 'finished_at_seconds',
                                                       'ready_by_end', 'public_status', 'public_score', 'feedback_score',
                                                       'private_score', 'checkpoint')},
                           actual_score=actual, actual_source=test.get('actual_source'),
                           archived_actual_score=test.get('actual_score') if identical else None,
                           private_status=status, snapshot_metric=case.get('raw_error'), snapshot_U=weak,
                           snapshot_W=strong, cost_usd=cost.get('observed_cost_usd'),
                           coverage=cost.get('coverage'), output_tokens=cost.get('output_tokens'))


def stage_statistics(costdir):
    """Retain original event tables alongside the publication subsets, never the provider or CLI logs."""
    traces = PRIVATE.parent / 'traces/index.csv'
    if traces.is_file():
        with traces.open(newline='') as f:
            write('analysis/conditions.csv', conditions(csv.DictReader(f), private=True), PRIVATE)
    for pattern in ('experiment/*/timeline.json', 'dual/*/timeline.json', '*/index.json'):
        for src in TTS.glob(pattern):
            target = PRIVATE / 'tts' / src.relative_to(TTS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
    for srcdir, dest, filenames in (
        (SCALE, 'scale-curves', ('inventory.json', 'scores.json', 'queued.json', 'registry.json', 'curves.json',
                                 'auarc.json', 'conic-subset.json', 'conic-v4-subset.json', 'scores.attempt1-20261126.json',
                                 'inventory.attempt1-20261126.json')),
        (COST, 'tts/cost', ('current.json',)),
        (costdir, 'tts/cost/' + costdir.name,
         tuple(p.name for p in costdir.iterdir() if p.suffix in ('.csv', '.html', '.json'))),
        (ROOT / 'var/raw', 'analysis', ('agent-behavior.json', 'agent-behavior-20261201.json', 'case-bootstrap.json',
                                       'traj-census.json', 'score-mapping-study.json', 'continuum-split-sim.json'))):
        (PRIVATE / dest).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            if (srcdir / name).is_file():
                shutil.copyfile(srcdir / name, PRIVATE / dest / name)


def main():
    costdir = COST / read(COST / 'current.json')['folder']
    with (costdir / 'points.csv').open(newline='') as f:
        costs = {(row['run'], row['test'] if row['point'] != 'final' else 'final'): row for row in csv.DictReader(f)}
    experiment, research = list(experiments()), list(dual())
    for c in experiment + research:
        cost = costs.get((c['run'], 'final'), {})
        c.update({k: cost.get(k) for k in USAGE})
    tests = list(timelines(experiment, research, costs))
    scale = read(ROOT / 'dashboard/scale.json')
    counts = dict(experiment=write('experiment.csv', experiment), dual=write('dual.csv', research),
                  conditions=write('conditions.csv', conditions(experiment + research)),
                  behaviour=write('behaviour.csv', behaviour(experiment)),
                  snapshots=write('snapshots.csv', tests),
                  exponential=write('exponential.csv', time_ratios(experiment, tests)),
                  tts=write('tts.csv', [dict(task=t['task'], **{k: v for k, v in r.items() if k not in ('first', 'last')})
                                        for t in scale['tasks'].values() if not t.get('dual') for r in t['rows']]),
                  averages=write('averages.csv', scale['average']['rows']))
    counts['snapshots_by_kind'] = dict(Counter(r['kind'] for r in tests))
    counts['snapshot_actuals'] = dict(Counter(r['kind'] for r in tests if r['actual_score'] is not None))
    counts['costed_finals'] = sum(bool(r['observed_cost_usd']) for r in experiment + research)
    counts['statistics'] = summary_stats.export(PUBLIC, PUBLIC)
    (PUBLIC / 'coverage.json').write_text(json.dumps(counts, indent=2) + '\n')
    stage_statistics(costdir)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()
