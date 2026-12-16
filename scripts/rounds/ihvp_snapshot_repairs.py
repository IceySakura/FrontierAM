"""Finish the two incomplete v4 snapshot measurements. Never rerun development or select by score."""
import argparse
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.ihvp_private import score_private

IDS = ('ihvp-sequence-v4-20261126T085407Z-00b25c', 'ihvp-sequence-v4-20261126T085407Z-ef5d65')
SCALE = runpy.run_path(str(ROOT / 'scripts/analyze/scale-curves.py'))
CURVES = SCALE['CURVES']
CONTROLS = SCALE['FORMAL'] / 'ihvp-v4'


def repair(grade=False):
    registry = {sub: key for key, sub in SCALE['load']('registry.json').items()}
    queue = SCALE['load']('queued.json')
    entries = {}
    for sub in IDS:
        original = f'ihvp-v4/{sub}-private'
        retry = f'ihvp-v4/{sub}-retry-20261216-private'
        if queue[sub]['direct'] not in (original, retry):
            raise ValueError('this snapshot already has another replacement')
        target = CURVES / retry
        if grade and not (target / 'summary.json').exists():
            from arena.tasks import TASKS
            from arena.cli import context, placement_for
            layout, broker, _ = context()
            task = TASKS['ihvp-sequence-v4']
            with broker.acquire('grade', task.grade_memory, f'ihvp incomplete snapshot {sub}') as lease:
                task.run_grader(CURVES / 'ihvp-v4/sources' / sub, target, placement_for(lease, layout), split='private')
        old = score_private(CURVES / original / 'summary.json', CONTROLS)
        if old['status'] != 'unmeasured':
            raise ValueError('refusing to replace a valid measurement')
        measured = score_private(target / 'summary.json', CONTROLS)
        if measured['score'] is None:
            raise RuntimeError(f'{sub} still unmeasured')
        entries[sub] = {'direct': retry, 'superseded_direct': original}
        print(json.dumps({'snapshot': registry[sub], 'old_cases': old['cases'], **measured,
                          'mapping': 'E>=U:0; W<=E<U:50*(U-E)/(U-W); E<W:100-50*E/W; invalid:0',
                          'U': score_private(CONTROLS / 'cg-private/summary.json', CONTROLS)['raw_error'],
                          'W': score_private(CONTROLS / 'lbfgs-private/summary.json', CONTROLS)['raw_error'],
                          'reference': 50, 'maximum': 100}))
    SCALE['record_queued'](entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grade', action='store_true', help='Run missing replacements on grade slots')
    repair(parser.parse_args().grade)
