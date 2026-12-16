"""Link public result rows to private evidence by ID without reading or running any submitted code.

    python3 -I scripts/paper/link_archive.py ../FrontierAM_databack/paper
    python3 -I scripts/paper/link_archive.py ../FrontierAM_databack/paper --run RUN
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

TABLES = Path(__file__).resolve().parents[2] / 'results/paper'


def rows(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def recovery(record):
    if not record or not record.get('files'):
        return 'no_files'
    gaps = set(record.get('gaps', {}))
    if not gaps:
        return 'complete'
    return 'cache_only' if gaps == {'cache'} else 'partial'


def link(paper, tables=TABLES):
    traces = {(r['store'], r['run']): r for r in rows(paper / 'traces/index.csv')}
    sources = json.loads((paper / 'submissions/index.json').read_text())['sources']
    finals = {(r['store'], r['submission']): r for r in sources if not r.get('test') and r.get('submission')}
    snapshots = {(r['store'], r['run'], r['test']): r for r in sources if r.get('test')}
    tests = defaultdict(list)
    for t in rows(tables / 'snapshots.csv'):
        tests[t['run']].append(f"test-{int(t['test']):02d}")
    for kind, store in [('experiment', 'store-v63'), ('dual', 'store-dual-ten')]:
        for cell in rows(tables / f'{kind}.csv'):
            run, sub = cell['run'], cell['submission']
            trace = traces.get((store, run), {})
            source = finals.get((store, sub))
            states = Counter(recovery(snapshots.get((store, run, k))) for k in tests[run])
            yield dict(kind=kind, task=cell['task'], model=cell['model'], setting=cell['setting'],
                       store=store, run=run, submission=sub, trace=trace.get('path'),
                       trace_recovery=trace.get('recovery', 'missing'), final_recovery=recovery(source),
                       missing_files=(source or {}).get('gaps', {}), test_recovery=dict(states))


def report(paper, run=None, tables=TABLES):
    counts = {}
    for row in link(paper, tables):
        if row['run'] == run:
            return row
        c = counts.setdefault(row['kind'], {k: Counter() for k in ('traces', 'finals', 'tests')})
        c['traces'][row['trace_recovery']] += 1
        c['finals'][row['final_recovery']] += 1
        c['tests'].update(row['test_recovery'])
    if run:
        raise SystemExit('Run not in the selected result tables')
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paper', type=Path)
    parser.add_argument('--run')
    parser.add_argument('--tables', type=Path, default=TABLES)
    args = parser.parse_args()
    print(json.dumps(report(args.paper, args.run, args.tables), indent=2))
