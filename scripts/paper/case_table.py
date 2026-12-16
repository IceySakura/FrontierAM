"""Build paired analysis units from the two GitHub repositories only (Python 3.10+).

Use the recorded choice of job, suite, filled shard or direct measurement, never the
best attempt. Outputs contain private instance IDs. Keep them in the data repository.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / 'results/paper'
sys.path.insert(0, str(HERE))
from reproduce import mapped


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def archives(folder):
    """Every completed delta includes a fresh catalogue but only changed measurements."""
    deltas = [p for p in folder.glob('delta-*') if (p / 'manifest.json').is_file()]
    return [folder, *sorted(deltas, key=lambda p: read(p / 'manifest.json')['started_utc'])]


def indexed(folder, include):
    positions = defaultdict(set)
    for row in rows(folder / 'index.csv'):
        if include(row):
            positions[row['volume']].add(int(row['line']))
    for name, lines in positions.items():
        if Path(name).name != name:
            raise ValueError('invalid volume name')
        with gzip.open(folder / name) as stream:
            for i, line in enumerate(stream, 1):
                if i in lines:
                    yield json.loads(line)
                    lines.remove(i)
                    if not lines:
                        break
        if lines:
            raise ValueError(f'truncated volume {name}')


def cohort(tables):
    selected, anchors = {}, {}
    for kind in ('experiment', 'dual'):
        for row in rows(tables / (kind + '.csv')):
            run, task = row['run'], row['task']
            if (run, '') in selected:
                raise ValueError(f'duplicate run: {run}')
            if row['W']:
                pair = row['U'], row['W']
                if anchors.setdefault(task, pair) != pair:
                    raise ValueError(f'mixed anchors: {task}')
            selected[run, ''] = dict(kind=kind, task=task, model=row['model'], setting=row['setting'],
                                     run=run, test='', submission=row['submission'], metric=row['metric'],
                                     score=row['P'] if kind == 'dual' else row['score'],
                                     status=row.get('status') or row.get('decision'), runner=row.get('metric_kind'))
    for test in rows(tables / 'snapshots.csv'):
        if test['kind'] != 'experiment':
            continue  # Dual snapshot reviews are a separate, incomplete study.
        key = test['run'], test['test']
        parent = selected[test['run'], '']
        if key in selected or parent['submission'] != test['submission']:
            raise ValueError(f'inconsistent snapshot: {key}')
        selected[key] = dict(parent, test=test['test'], score=test['private_score'], metric=test['snapshot_metric'],
                             status=test['private_status'])
    return selected, anchors


def binding(row):
    return row.get('dev_run'), str(row.get('test') or '')


def catalogue(latest, selected):
    refs, suite_scores, cubature = {}, {}, {}
    tasks = {cell['task'] for cell in selected.values()}

    def include(row):
        return (row['type'] == 'baseline' and row['store'] == 'store-v63'
                and row['task'] in tasks and row['task'].startswith('blackbox-')
                or row['type'] in ('solution_score', 'dual_result', 'curve_score', 'curve_suite_score')
                and binding(row) in selected)

    for row in indexed(latest, include):
        kind, key = row['type'], binding(row)
        if kind == 'baseline':
            if row['active']:
                strong = row['evidence']['metrics']['parts']['strong']['rows']
                cubature[row['task']] = {r['id']: r for r in strong}
            continue
        if kind == 'curve_suite_score':
            suite_scores[row['suite']] = row['scoring']
            continue
        if kind == 'solution_score' and not row['current']:
            continue
        if not key[1] and row.get('submission') != selected[key]['submission']:
            continue
        if key in refs:
            raise ValueError(f'multiple selected measurements: {key}')
        refs[key] = row
    for ref in refs.values():
        if ref['type'] == 'curve_score' and ref.get('suite') in suite_scores:
            ref['scoring'] = suite_scores[ref['suite']]
    return refs, cubature


def gather(folders, refs):
    """A later record of the same job replaces it, not all other shards of its suite."""
    targets, direct = {}, {}
    for key, ref in refs.items():
        store = ref['store']
        if ref['task'] in ('exponential-v3', 'galaxy-gravity-v4'):
            continue  # Use merged scoring records, not individual timings or calls.
        if ref['task'] == 'polarization-demosaicking-v3' and not key[1]:
            continue
        if ref.get('direct_id'):
            targets[store, ref['direct_id']] = key
        for field in (ref.get('job_id'), ref.get('suite'), ref.get('scoring', {}).get('fill_suite')):
            if field:
                targets[store, field] = key

    def include(row):
        store = row['store']
        if row['type'] == 'direct':
            # A regrade can finish in one cut and be adopted only in the next.
            # The directory is stable even if the earlier index had no run ID.
            return (store, f"ihvp-v4/{row['method']}-private") in targets
        return (row['type'] == 'job' and row['state'] not in ('superseded', 'abandoned') and
                ((store, row['job_id']) in targets or (store, row['suite']) in targets))

    jobs = {}
    for folder in folders:
        for row in indexed(folder, include):
            if row['split'] != 'private':
                continue
            if row['type'] == 'direct':
                locator = row['store'], row['direct_id']
                if locator in targets:
                    direct[targets[locator]] = row['parts']['candidate']['cases']
            else:
                locator = row['store'], row['job_id']
                key = targets.get(locator) or targets[row['store'], row['suite']]
                part = row['parts'].get('candidate') or {}
                cases = part.get('cases', [])
                if row['task'] == 'polarization-demosaicking-v3' and key[1]:
                    # per_scene.csv also has the 16 feedback scenes; the driver
                    # records exactly the scored 116 in its scene_rmse map.
                    cases = [dict(scene=name, mean_rmse=value)
                             for name, value in part['metrics'].get('scene_rmse', {}).items()]
                jobs[locator] = key, cases if row['state'] == 'done' else []
    result = defaultdict(list, direct)
    for key, cases in jobs.values():
        result[key].extend(cases)
    return result


def unit(name, value, group=(), **fields):
    if name is None or not math.isfinite(value):
        raise ValueError('missing unit ID or invalid metric')
    return dict(case=name, group=group, value=value, **fields)


def units(cell, ref, cases, strong, matrices):
    """One scoring unit per row. Units with a common parent need not be independent."""
    task = cell['task']
    score = ref.get('scoring', {})
    if task == 'exponential-v3':
        results = score['case_results']
        if set(results) != matrices.keys():
            raise ValueError('incomplete exponential catalogue: include the corrected matrix-label delta')
        for name, r in results.items():
            case = matrices[name]
            if case['role'] != 'scored':
                continue
            ratio = r.get('relative_time')
            group = tuple(case[f] for f in ('precision', 'scenario', 'family', 'mother'))
            yield unit(name, 100 / (1 + ratio) if r['valid'] else 0., group, observed=ratio, valid=r['valid'],
                       seconds=r.get('time_seconds'), reference=r['reference_time_seconds'], winner=score['winners'][name])
        return
    if task == 'galaxy-gravity-v4':
        for name, value in score['per_group_cells'].items():
            yield unit(name, value, valid=name not in score['failed_cells'])
        return
    if task == 'polarization-demosaicking-v3' and not cell['test']:
        # The official 116-scene merge excludes the feedback holdout and honors accepted cold-start regrades.
        for name, value in score['candidate']['scene_rmse'].items():
            yield unit(name, value)
        return
    for r in cases:
        name = r.get('case_id') or r.get('id') or r.get('case')
        sec = r.get('wall_s', r.get('seconds', r.get('elapsed_sec', r.get('elapsed_seconds'))))
        kwargs = dict(seconds=sec, status=r.get('status'), category=r.get('category') or r.get('stratum'))
        if cell['kind'] == 'dual':
            yield unit(name, r['accuracy'], (r['category'],), calls=r.get('calls'), **kwargs)
        elif task.startswith('conic'):
            yield unit(name, int(r['success']), category=r['group'], seconds=r.get('median_elapsed_seconds'),
                       valid=r['success'], status=r.get('reason_code'))
        elif task.startswith('trajectory-covariance'):
            value = r.get('loss')
            yield unit(name, value if value is not None else math.sqrt(r['d']), (r['model'], r['length']),
                       parent=r['parent'], valid=value is not None, **kwargs)
        elif task.startswith('species-tree'):
            yield unit(name, r['missed_splits'] / r['possible_splits'], **kwargs)
        elif task.startswith('continuum-estimation'):
            yield unit(name, 12 + math.log10(min(1., max(1e-12, r['loss']))), observed=r['loss'], **kwargs)
        elif task.startswith('fluorescence-deconvolution'):
            yield unit(name, min(1., r['nmse']), observed=r['nmse'], **kwargs)
        elif task.startswith('ihvp-sequence'):
            yield unit(name, r['energy_loss'], **kwargs)
        elif task.startswith('polarization-demosaicking'):
            yield unit(r['scene'], r['mean_rmse'], **kwargs)
        elif task.startswith('blackbox-cubature'):
            baseline = strong[task][name]
            if not baseline['ok'] or (r['family'], r['dimension']) != (baseline['family'], baseline['dimension']):
                raise ValueError('incorrect paired cubature reference')
            ref_error = max(-15., min(0., baseline['log10_rel_error']))
            error = max(-15., min(0., r['log10_rel_error'])) if r['ok'] else 0.
            gain = max(-2., min(2., ref_error - error))
            yield unit(name, gain, (r['family'], r['dimension']), observed=error, reference=ref_error,
                       valid=r['ok'], calls=r.get('queries'), **kwargs)
        else:
            raise ValueError(f'unknown task: {task}')


def weighted(records, geometric):
    """Return the pooled metric and leave each row's coefficient for paired analysis."""
    groups, children = Counter(), defaultdict(set)
    if not records or len({r['case'] for r in records}) != len(records):
        raise ValueError('empty or duplicate scoring units')
    for r in records:
        g = r['group']
        groups[g] += 1
        for depth, v in enumerate(g):
            children[g[:depth]].add(v)
    for r in records:
        g = r['group']
        r['weight'] = 1 / (groups[g] * math.prod(len(children[g[:d]]) for d in range(len(g))))
    if geometric:
        return math.exp(math.fsum(r['weight'] * math.log(r['value']) for r in records))
    return math.fsum(r['weight'] * r['value'] for r in records)


def close(a, b, label, tol=1e-8):
    if not math.isclose(float(a), float(b), abs_tol=tol):
        raise ValueError(f'{label}: measured {a}, published {b}')


def build(paper, tables, manifest, out):
    folders = archives(paper / 'evaluations')
    selected, anchors = cohort(tables)
    refs, strong = catalogue(folders[-1], selected)
    measured = gather(folders, refs)
    matrices = {r['id']: r for r in read(manifest)['cases']}
    summary, totals = [], Counter()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        with gzip.open(work / 'units.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=3) as f:
            columns = 'task model setting run test case group category parent weight value observed reference winner valid status seconds calls'
            writer = csv.DictWriter(f, fieldnames=columns.split(), lineterminator='\n')
            writer.writeheader()
            for key, cell in selected.items():
                ref = refs.get(key, {})
                task = cell['task']
                stage = 'snapshot' if cell['test'] else cell['kind']
                weak, anchor = anchors[task]
                if cell['test'] and task.startswith('conic') and ref.get('measurement') == 'measured':
                    weak, anchor = (ref['scoring'][k] for k in ('p0', 'p_B'))
                row = dict(cell, U=weak, W=anchor, basis=ref.get('direct_id') or ref.get('suite') or ref.get('job_id'),
                           measurement=ref.get('measurement') or 'measured',
                           fill_suite=ref.get('scoring', {}).get('fill_suite'), units=0, aggregate=None)
                summary.append(row)
                if cell['score'] == '' or ref.get('measurement') == 'unmeasured':
                    row.update(measurement='unmeasured', metric=None, score=None)
                    totals[stage + '_unmeasured'] += 1
                    continue
                if cell['status'] in ('empty', 'invalid_submission', 'submission_failure'):
                    close(cell['score'], 0, key)
                    row['measurement'] = 'invalid_submission'
                    totals[stage + '_invalid'] += 1
                    continue
                if not ref or ref['task'] != task:
                    raise ValueError(f'{key}: selected measurement absent from archive')
                records = list(units(cell, ref, measured[key], strong, matrices))
                if task == 'ihvp-sequence-v4' and len(records) != 30:
                    raise ValueError(f'{key}: incomplete IHVP sequence pool')
                if task == 'polarization-demosaicking-v3' and len(records) != 116:
                    raise ValueError(f'{key}: incorrect polarization scene pool')
                term = weighted(records, cell['runner'] == 'time')
                if task == 'exponential-v3':
                    value = term
                else:
                    if cell['metric'] != '':
                        close(term, cell['metric'], key)
                    value = mapped(task, term, float(weak), float(anchor))
                close(value, cell['score'], key, .000501 if stage == 'experiment' else 1e-7)
                row.update(units=len(records), aggregate=term)
                totals[stage + '_checked'] += 1
                totals[stage + '_units'] += len(records)
                for record in records:
                    record['group'] = json.dumps(record['group'], separators=(',', ':'))
                    writer.writerow({**{k: cell[k] for k in ('task', 'model', 'setting', 'run', 'test')}, **record})
        with (work / 'measurements.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(summary)
        for file in work.iterdir():
            file.replace(out / file.name)
    return dict(totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paper', type=Path, help='FrontierAM_databack/paper')
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--manifest', type=Path, help='v3 exponential private manifest, default: sibling tasks directory')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    manifest = args.manifest or args.paper.parent / 'tasks/exponential/versions/v3/data/private/manifest.json'
    print(json.dumps(build(args.paper, args.tables, manifest, args.out), indent=2))
