"""species-tree v3 r2 selection (tasks/species-tree/references/r2/SELECTION.md) from the tuning records.

A config qualifies if all 22 public cases succeed with wall <= 108 s; the lowest total of missed splits wins (ties: the
shorter median wall), and it replaces the current reference (weighted TREE-QMC, hybrid, norm_atax 2) only if strictly
better. `check` rows: the winner's three repeats, each case <= 108 s.

Usage: species-r2-select.py RESULTS.jsonl"""
import json
import statistics
import sys

LIMIT, CASES = 108.0, 22
CURRENT = {'method': 'tqmc', 'weight': 'h', 'norm': '2'}


def key(row: dict) -> str:
    return json.dumps({k: row[k] for k in sorted(row) if k in ('method', 'weight', 'norm', 'mode', 'rounds')})


rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
grid, check = {}, {}
for r in rows:
    (grid if r['tag'] == 'grid' else check).setdefault(key(r), []).append(r)
ranked = []
for k, rs in grid.items():
    walls = [r['wall_s'] or 1e9 for r in rs]
    ok = len(rs) == CASES and all(r['ok'] for r in rs) and max(walls) <= LIMIT
    ranked.append({'config': json.loads(k), 'cases': len(rs), 'qualified': ok, 'missed': sum(r['missed'] for r in rs),
                   'error': sum(r['missed'] for r in rs) / (len(rs) * 247), 'median_wall': statistics.median(walls),
                   'max_wall': max(walls), 'failures': sum(not r['ok'] for r in rs)})
ranked.sort(key=lambda c: (not c['qualified'], c['missed'], c['median_wall']))
current = next((c for c in ranked if c['config'] == CURRENT), None)
for c in ranked:
    print(json.dumps(c))
best = next((c for c in ranked if c['qualified']), None)
verdict = {'current': current, 'winner': best,
           'replace': bool(best and current and best['config'] != CURRENT and best['missed'] < current['missed'])}
if best and key(best['config']) in check:
    reps = check[key(best['config'])]
    verdict['check'] = {'runs': len(reps), 'failures': sum(not r['ok'] for r in reps),
                        'max_wall': max(r['wall_s'] or 1e9 for r in reps)}
    verdict['check']['passed'] = len(reps) == 3 * CASES and not verdict['check']['failures'] and verdict['check']['max_wall'] <= LIMIT
print(json.dumps({'verdict': verdict}))
