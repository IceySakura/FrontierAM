"""Promote a verified experiment revision and rebuild its dependent views as one publication.

Use nexus/.venv/bin/python scripts/rounds/board_revision.py cubature|trajectory|exponential|polarization
with --after PID ... to start on completion of existing grade queues. The default
is a readiness check. --apply updates the board only after all evidence is present.
No developer session, model API or request to regrade a submission.
"""
import argparse
import fcntl
import json
import os
import runpy
import select
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analyze.cubature_feedback_audit import TASK as CUBE, audit, repairs
from scripts.rounds import exp_panel_r4, polar_r4
from scripts.rounds.experiment_batch import PUBLISH, RERUNS, SCALE
from scripts.rounds.trajectory_r3 import TRAJ, run as trajectory

OPS = ROOT / '.venv-ops/bin/python'
TASKS = {'cubature': CUBE, 'trajectory': TRAJ, 'exponential': exp_panel_r4.TASK,
         'polarization': polar_r4.POLAR}


def wait_for(pids):
    live = set()
    for pid in set(pids):
        try:
            live.add(os.pidfd_open(pid))
        except ProcessLookupError:
            pass
    while live:
        ready, _, _ = select.select(list(live), [], [])
        for fd in ready:
            os.close(fd)
            live.remove(fd)


def rebuild(task):
    scale = runpy.run_path(str(SCALE))
    scale['inventory']()
    scale['collect']()
    if task == polar_r4.POLAR:
        polar_r4.check_snapshots()
    scale['build_curves']()
    state = scale['load']('curves.json')
    if len(state['complete']) != 10 or len(state['average_at']) != 11:
        raise ValueError('not all ten tasks and eleven models have complete curves')
    if task == CUBE and audit()['mismatches']:
        raise ValueError('inconsistent cubature feedback on the new panel')
    scale['export']()
    for args in (('scripts/analyze/agent-behavior.py',),
                 ('scripts/analyze/tts_archive.py', '--kind', 'experiment'),
                 ('scripts/analyze/cost_score.py',), ('scripts/analyze/cost_coverage.py',),
                 ('scripts/paper/export_tables.py',)):
        subprocess.run([OPS, *args], check=True, cwd=ROOT)
    report = json.loads(subprocess.check_output(
        [OPS, '-I', 'scripts/paper/reproduce.py', '--summary'], cwd=ROOT))
    if report['experiment_cells'] != 220 or report['experiment_tasks'] != 10:
        raise ValueError('experiment export did not reproduce 220 finals')
    print('Reproduced', json.dumps(report), flush=True)
    subprocess.run([OPS, 'scripts/site/refresh_experiments.py', PUBLISH['TASKS'][task]], check=True, cwd=ROOT)


def revise(task, apply):
    if task == CUBE:
        verification = repairs()
        print(json.dumps(verification), flush=True)
        if not verification['ready']:
            raise SystemExit('cubature TTS incomplete; both original attempts remain on the board')
    elif task == TRAJ:
        trajectory('stage')
    elif task == polar_r4.POLAR:
        polar_r4.upgrade(apply)
    if not apply:
        return
    if task == TRAJ:
        trajectory('apply')
    elif task == exp_panel_r4.TASK:
        exp_panel_r4.activate()
    PUBLISH['main']([task], accept_repairs=task == CUBE)
    rebuild(task)
    subprocess.run(['systemctl', 'restart', 'frontieram-dashboard-build.service'], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=TASKS)
    parser.add_argument('--after', type=int, nargs='+', default=[])
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--leased', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.leased:
        if not os.environ.get('LEASE_CPUSET'):
            raise SystemExit('missing pinned worker')
        # Hierarchical timing resampling is expensive. Only lock publication for the final swap.
        if args.target == 'exponential':
            with (RERUNS / 'exp-panel-r4-stage.lock').open('a') as stage:
                fcntl.flock(stage, fcntl.LOCK_EX)
                if not exp_panel_r4.stage():
                    return
        with (RERUNS / 'publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            revise(TASKS[args.target], args.apply)
        return
    if args.after:
        print('Waiting without occupying a slot for grade queues:', *args.after, flush=True)
        wait_for(args.after)
    env = dict(os.environ, PYTHONPATH=str(ROOT), FRONTIERAM_RUNTIME=str(ROOT / '.runtime-recal'),
               PYTHONDONTWRITEBYTECODE='1', FRONTIERAM_LOCAL_ONLY='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    subprocess.run([OPS, 'scripts/ops/with_lease.py', '--pin', '--kind', 'grade', '--memory-gib', '2',
                    '--timeout', '43200', '--label', 'verified board revision', '--', sys.executable,
                    __file__, args.target, '--leased', *(['--apply'] if args.apply else [])],
                   check=True, cwd=ROOT, env=env)


if __name__ == '__main__':
    main()
