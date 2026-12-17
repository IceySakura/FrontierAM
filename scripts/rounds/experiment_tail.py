"""Reuse the two cubature developer lanes after that queue ends.

One lane per remaining task, from the opposite end of its existing list. No new
cells, attempts or automatic model retries. The original lanes take the head.
"""
import argparse
import fcntl
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rounds.experiment_batch import RERUNS, SCALE, TASKS, develop, log, panel, readiness
from scripts.rounds.experiment_services import pid
from scripts.paper.round_status import observe

FINISHED = {'frozen', 'graded', 'invalid_submission'}


def states(task):
    return {(m, mode): observe('new_version', task, m, mode, 1)[0]['state'] for m, mode in panel(task)}


def next_cell(source, target):
    """Only lend a lane once both source developers finished and target singles are closed."""
    if not source or not set(source.values()) <= FINISHED:
        return None
    if any(state not in FINISHED for (_, setting), state in target.items() if setting == 'single'):
        return None
    if not set(target.values()) <= FINISHED | {'planned', 'requested', 'started'}:
        return None
    pending = [k for k, state in target.items() if state == 'planned' and k[1] == 'iterative']
    # Keep the next two assignments for the lead lane. A path already opened,
    # even if it has not acquired a lease, is never a candidate.
    return pending[-1] if len(pending) > 2 else None


def pending_tests(scale, row):
    from scripts.analyze.experiment_cohort import snapshot_record
    registry, queue = (scale['load'](name) for name in ('registry.json', 'queued.json'))
    task = row['task']
    for item in scale['snapshot_rows'](task, task, row, row['run'], None):
        if item.get('final') or (task in scale['CHECKPOINT_TASKS'] and not item['checkpoint']):
            continue
        if not item['archive_present'] and item['public_status'] == 'invalid_submission':
            continue
        if snapshot_record(scale, scale['key'](item), row, item['test'], registry, queue) is None:
            return True
    return False


def assist(task, after, key):
    from scripts.rounds.board_revision import wait_for
    from scripts.rounds.experiment_grading import process

    log('tail_waiting', task=task, after=after)
    wait_for([after])
    source = states(TASKS[0])
    completed = []
    owner = pid('dev-' + task)
    if owner and next_cell(source, states(task)):
        readiness(task)
    while owner and pid('dev-' + task) == owner:
        cell = next_cell(source, states(task))
        if not cell:
            break
        model, setting = cell
        # develop uses exclusive creation of the normal -1.log. Only its
        # creator can enter `bench develop`; a collision never pays twice.
        try:
            _, event = develop(task, model, setting, key)
        except FileExistsError:
            break
        completed.append(cell)
        log('tail_finished', task=task, model=model, setting=setting, status=event['status'])
    log('tail_released', task=task, cells=len(completed))
    if not completed:
        return
    # The regular observers see every finish. In case the lead process exited
    # before a tail attempt finished, close just those gaps after the observers
    # have released their locks. Registered snapshots and suites are reused.
    for phase in ('final', 'tts'):
        unit = pid(phase + '-' + task)
        if unit:
            wait_for([unit])
        scale = runpy.run_path(str(SCALE)) if phase == 'tts' else None
        with (RERUNS / f'{task}-{phase}-grading.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            for model, setting in completed:
                row, _ = observe('new_version', task, model, setting, 1)
                if phase == 'final' and row['state'] == 'graded':
                    continue
                if phase == 'tts' and not pending_tests(scale, row):
                    continue
                if not process(task, model, setting, phase, scale, workers=1):
                    raise RuntimeError(f'{task}/{model}: incomplete {phase}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task', choices=TASKS[1:])
    ap.add_argument('--after', type=int, required=True)
    ap.add_argument('--develop', action='store_true', required=True)
    ap.add_argument('--key-file', type=Path, default=Path('/root/.frontieram/aihub.key'))
    opts = ap.parse_args()
    os.environ['FRONTIERAM_RUNTIME'] = str(ROOT / ('.runtime-conic-v4' if opts.task == 'conic-v4' else '.runtime-recal'))
    with (RERUNS / f'{opts.task}-tail.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assist(opts.task, opts.after, opts.key_file)
