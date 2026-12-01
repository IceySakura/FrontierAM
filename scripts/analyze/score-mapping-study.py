"""Why v6.3 scores bunch around 50, why strong models stop near 55-65, and where the test-time curves jump (12-01).

1. Per task: the board's formal scores (newest group), their spread, and how far the best cell is below the strong
   reference in the raw metric.
2. The same raw results under two alternative upper halves: log-linear from the strong reference W to W^2/U (one more
   weak-to-strong factor), and log-linear for both halves; galaxy keeps its log scale with 100 moved from 1e-15 to
   W^2/U. Shows whether the weak-to-strong span alone could serve as the 100-point anchor.
3. From the test-time curves (var/raw/scale-curves): consecutive graded snapshots per task, large jumps, drops to 0
   and their reasons, and how often the feedback moved in the same direction as the private score.

Usage: score-mapping-study.py   -> var/raw/score-mapping-study.json
"""

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('scale_curves', ROOT / 'scripts/analyze/scale-curves.py')
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

SUBFOLDER = {'polarization-demosaicking': 'v3', 'galaxy-gravity': 'v4', 'ihvp-sequence': 'v4'}
LINEAR = {'continuum-estimation': 'continuum-estimation', 'fluorescence-deconvolution': 'fluorescence-deconvolution',
          'polarization-demosaicking': 'polarization-demosaicking-v3'}
ERROR_TASKS = ('polarization-demosaicking', 'species-tree', 'ihvp-sequence', 'trajectory-covariance', 'continuum-estimation',
               'fluorescence-deconvolution', 'galaxy-gravity')


def board(family: str):
    meta = json.loads((ROOT / 'tasks' / family / 'meta.json').read_text())
    for r in meta['result_groups'][0]['results']:
        setting = {'单轮': 'single', '迭代': 'iterative'}[r['setting']]
        folder = ROOT / 'tasks' / family / 'solutions/v6.3' / SUBFOLDER.get(family, '') / f'{r["model"]}-{setting}-{r.get("attempt", 1)}'
        score = json.loads((folder / 'score.json').read_text()) if (folder / 'score.json').exists() else None
        yield r, score


def raw_and_anchors(family: str, s: dict) -> tuple:
    if family in LINEAR:
        weak, strong = sc.active_anchors(LINEAR[family])
        return (s.get('candidate') or {}).get('raw_error', s.get('raw_error')), weak, strong
    if family == 'ihvp-sequence':
        return s['candidate']['raw_error'], s['anchors']['weak'], s['anchors']['strong']
    if family == 'galaxy-gravity':
        return s.get('per_group_raw_error') or s['candidate']['raw_error'], s['weak']['raw_error'], s['strong']['raw_error']
    return s['candidate']['raw_error'], s['weak']['raw_error'], s['strong']['raw_error']


def spread(values: list[float]) -> dict:
    pos = sorted(v for v in values if v > 0)
    if not pos:
        return {}
    return {'nonzero': len(pos), 'median': statistics.median(pos), 'q1': pos[len(pos) // 4], 'q3': pos[(3 * len(pos)) // 4],
            'in_40_60': sum(40 <= v <= 60 for v in pos), 'max': pos[-1], 'at_100': sum(v >= 99.95 for v in pos)}


def distribution() -> dict:
    out = {}
    for meta_path in sorted((ROOT / 'tasks').glob('*/meta.json')):
        meta = json.loads(meta_path.read_text())
        if not meta.get('board', True) or not meta['result_groups']:
            continue
        scores = [r['score'] for r in meta['result_groups'][0]['results'] if r.get('score') is not None]
        out[meta['name']] = {'cells': len(scores), 'zeros': sum(s == 0 for s in scores), **spread(scores)}
    return out


def alternatives() -> dict:
    out = {}
    for family in ERROR_TASKS:
        current, upper, both = [], [], []
        best = None
        for r, s in board(family):
            if not s or not r.get('score'):
                continue
            raw, weak, strong = raw_and_anchors(family, s)
            if raw is None:
                continue
            current.append(r['score'])
            best = raw if best is None else min(best, raw)
            log_up = 50 + 50 * math.log(strong / raw) / math.log(weak / strong)
            if family == 'galaxy-gravity':
                upper.append(r['score'] if raw >= strong else min(100.0, log_up))
                both.append(upper[-1])
            else:
                upper.append(r['score'] if raw >= strong else min(100.0, log_up))
                both.append(max(0.0, min(100.0, log_up)))
        out[family] = {'weak_over_strong': weak / strong, 'best_over_strong': best / strong, 'current': spread(current),
                       'log_upper_half': spread(upper), 'log_both_halves': spread(both)}
    return out


def curve_jumps() -> dict:
    curves = json.loads((sc.OUT / 'curves.json').read_text())
    out = {}
    for cell in curves['cells'].values():
        graded = [t for t in cell['tests'] if t['private'] is not None]
        row = out.setdefault(cell['task'], {'pairs': 0, 'up': 0, 'down': 0, 'jumps_over_10': 0, 'to_zero': 0, 'from_zero': 0,
                                            'feedback_same_direction': 0, 'feedback_compared': 0})
        for a, b in zip(graded, graded[1:]):
            delta = b['private'] - a['private']
            row['pairs'] += 1
            row['up'] += delta > 2
            row['down'] += delta < -2
            row['jumps_over_10'] += abs(delta) > 10
            row['to_zero'] += b['private'] == 0 < a['private']
            row['from_zero'] += a['private'] == 0 < b['private']
            if a['public'] is not None and b['public'] is not None and abs(delta) > 2:
                row['feedback_compared'] += 1
                row['feedback_same_direction'] += (b['public'] > a['public']) == (delta > 0)
    return out


def main() -> None:
    result = {'distribution': distribution(), 'alternatives': alternatives(), 'curve_jumps': curve_jumps()}
    (ROOT / 'var/raw/score-mapping-study.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    for family, d in result['distribution'].items():
        print(f'{family:28s} cells {d["cells"]:2d} zeros {d["zeros"]:2d} median {d.get("median", 0):5.1f} '
              f'in[40,60] {d.get("in_40_60", 0):2d}/{d.get("nonzero", 0):2d} max {d.get("max", 0):5.1f}')
    for family, d in result['alternatives'].items():
        print(f'{family:28s} U/W {d["weak_over_strong"]:6.2f} best/W {d["best_over_strong"]:.3g} | max now {d["current"]["max"]:5.1f}, '
              f'log upper {d["log_upper_half"]["max"]:5.1f} ({d["log_upper_half"]["at_100"]} at 100)')
    for task, d in result['curve_jumps'].items():
        print(f'{task:30s} pairs {d["pairs"]:3d} up {d["up"]:3d} down {d["down"]:3d} |jump|>10 {d["jumps_over_10"]:3d} '
              f'to 0 {d["to_zero"]:2d} | feedback same direction {d["feedback_same_direction"]}/{d["feedback_compared"]}')


if __name__ == '__main__':
    main()
