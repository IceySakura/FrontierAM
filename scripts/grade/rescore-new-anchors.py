"""Rescore the v6.3 cells of a new version on the task's active private baseline after its strong reference changed
(results/BASELINE_POLICY.md: every cell of the task is rescored on the new anchors). The candidates' per-case results
do not change; only the anchors move.

continuum-estimation-v2 and fluorescence-deconvolution-v2: the original log loss or capped nMSE is mapped
with the active baseline's U (weak) and W (strong).
blackbox-cubature-v4: the paired gain G is recomputed from the candidate's per-case log10 errors against the active
baseline's strong rows and G0 from its weak rows, and mapped as the driver maps them.

A cell already scored on the active baseline is left as it is. Otherwise the previous score.json is kept as
score.<baseline it was scored on>.json and the new one records the baseline under "rescored".
Usage: PYTHONPATH=. rescore-new-anchors.py TASK [--dry-run]
"""
import argparse
import json
import shutil

from pathlib import Path

import arena.tasks  # noqa: F401  (registers the task classes)
from arena.operator_drivers.blackbox_cubature import paired_result
from arena.operator_tasks import score_100
from arena.tasks import TASKS

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / 'var/stores/store-v63'
CELLS = {'continuum-estimation-v2': 'continuum-estimation/solutions/v6.3/v2',
         'fluorescence-deconvolution-v2': 'fluorescence-deconvolution/solutions/v6.3/v2',
         'blackbox-cubature-v4': 'blackbox-cubature/solutions/v6.3/v4'}


def active(task: str) -> tuple[str, dict]:
    root = STORE / 'baselines' / task
    baseline = (root / 'ACTIVE').read_text().strip()
    return baseline, json.loads((root / baseline / 'baseline.json').read_text())['metrics']['parts']


def scored_on(cell: dict) -> str | None:
    if cell.get('rescored'):
        return cell['rescored']['baseline']
    result = STORE / 'results' / str(cell.get('id')) / 'score.json'
    return json.loads(result.read_text()).get('baseline') if result.exists() else None


def rescore(task: str, cell: dict, parts: dict) -> dict | None:
    candidate = cell.get('candidate') or {}
    if candidate.get('status') != 'ok':
        return None                      # an invalid submission keeps its 0
    if task in ('continuum-estimation-v2', 'fluorescence-deconvolution-v2'):
        weak, strong = parts['weak']['raw_error'], parts['strong']['raw_error']
        return {'score': score_100(candidate['raw_error'], weak, strong), 'raw_error': candidate['raw_error'],
                'anchors': {'weak': weak, 'strong': strong}}
    # Preserve the per-instance `ok` verdict: the paired scorer assigns the error cap to failed cases.
    measurements = (candidate, parts['weak'], parts['strong'])
    if any(part.get('status') != 'ok' or len(part['rows']) != part['cases'] for part in measurements):
        raise ValueError('incomplete cubature measurement')
    return paired_result(*(part['rows'] for part in measurements), guard=TASKS[task].guard)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=sorted(CELLS))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    baseline, parts = active(args.task)
    for path in sorted((ROOT / 'tasks' / CELLS[args.task]).glob('*/score.json')):
        cell = json.loads(path.read_text())
        old = scored_on(cell)
        new = rescore(args.task, cell, parts)
        line = {'cell': path.parent.name, 'scored_on': old, 'active': baseline, 'score': cell.get('score'),
                'new_score': None if new is None else new['score']}
        if new is not None and old != baseline and not args.dry_run:
            keep = path.with_name(f'score.{old}.json')
            if not keep.exists():
                shutil.copyfile(path, keep)
            cell['score'] = new['score']
            cell['rescored'] = {'baseline': baseline, **{k: v for k, v in new.items() if k != 'score'}}
            path.write_text(json.dumps(cell, indent=1) + '\n')
            line['written'] = True
        print(json.dumps(line))


if __name__ == '__main__':
    main()
