"""Launch the v6.3 experimental cohort as independent host services, not IDE child processes.

Run with the nexus Python. Default: inspect only. --resume includes grading and
backups; --develop explicitly opts in to the remaining model sessions.
Development and all scoring still go through the existing slot broker.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rounds.experiment_batch import RERUNS, TASKS, TAGS, panel

PREFIX = 'frontieram-exam-'
PY = ROOT / 'nexus/.venv/bin/python'
CHECKPOINT = ROOT / 'scripts/paper/checkpoint.py'
PRIOR = {('conic-v4', 'final'): 'resume-conic-core',
         ('fluorescence-deconvolution-v3', 'final'): 'resume-fluor-core',
         ('blackbox-cubature-v6', 'tts'): 'resume-tts'}


def pid(unit):
    result = subprocess.run(['systemctl', 'show', PREFIX + unit + '.service', '-p', 'MainPID', '--value'],
                            capture_output=True, text=True)
    return int(result.stdout.strip() or 0)


def start(unit, log, *args, backup=False):
    active = pid(unit)
    if active:
        return active
    runtime = ROOT / ('.runtime-conic-v4' if 'conic-v4' in args else '.runtime-recal')
    env = ['HOME=' + str(Path.home()), 'PYTHONPATH=' + str(ROOT), 'PYTHONDONTWRITEBYTECODE=1',
           'PATH=' + str(Path.home() / '.local/bin') + ':/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'FRONTIERAM_RUNTIME=' + str(runtime), 'FRONTIERAM_LOCAL_ONLY=1',
           'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'NUMEXPR_NUM_THREADS=1']
    subprocess.run(['systemd-run', '--collect', '--quiet', '--service-type=exec', '--unit=' + PREFIX + unit,
                    '--working-directory=' + str(ROOT), *('--setenv=' + setting for setting in env),
                    '--property=StandardOutput=append:' + str(RERUNS / log), '--property=StandardError=inherit',
                    *(['--property=Nice=19', '--property=IOSchedulingClass=idle'] if backup else []),
                    str(PY), '-u', *map(str, args)], check=True)
    return pid(unit)


def lend_idle_lanes():
    """Only the two lanes of the completed cubature queue can be reassigned."""
    source = pid('dev-' + TASKS[0])
    if not source:
        return {}
    return {'tail-' + task: start('tail-' + task, f'experiment-{task}.jsonl',
                                  'scripts/rounds/experiment_tail.py', task, '--after', source, '--develop')
            for task in TASKS[1:] if pid('dev-' + task)}


def resume(develop):
    active = {}
    for task in TASKS:
        unit, log = 'dev-' + task, f'experiment-{task}.jsonl'
        developer = pid(unit)
        missing = [(model, mode) for model, mode in panel(task)
                   if not (RERUNS / f'v63-{TAGS[model]}-{mode}-{task}-1.log').exists()]
        if not developer and missing and develop:
            developer = start(unit, log, 'scripts/rounds/experiment_batch.py', task, '--lanes',
                              2 if task == 'blackbox-cubature-v6' else 1, '--develop-only')
        if developer:
            active[unit] = developer
        for phase in ('final', 'tts'):
            unit = f'{phase}-{task}'
            prior = pid(PRIOR[task, phase]) if (task, phase) in PRIOR else 0
            active[unit] = start(unit, log, 'scripts/rounds/experiment_grading.py', task, phase,
                                 *(['--developer', developer] if developer else []),
                                 *(['--after', prior] if prior else []))
    if develop:
        active.update(lend_idle_lanes())
    processes = sorted({n for n in active.values() if n})
    if processes:
        for name, options in (('milestones', ['--milestones', '11']), ('cuts', [])):
            active[name] = start(name, f'experiment-{name}.log', CHECKPOINT, '--kind', 'grade', '--sync',
                                 '--token-file', Path.home() / '.frontieram/github.token',
                                 '--after', *processes, *options, backup=True)
    return active


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Start missing graders and event-based backups')
    parser.add_argument('--develop', action='store_true', help='Also schedule missing paid development')
    args = parser.parse_args()
    if args.develop and not args.resume:
        parser.error('--develop requires --resume')
    if args.resume:
        if not (Path.home() / '.frontieram/github.token').is_file():
            parser.error('missing private backup credential file')
        print(json.dumps(resume(args.develop), sort_keys=True))
    else:
        os.execvp('systemctl', ['systemctl', 'list-units', '--no-pager', '--plain', PREFIX + '*.service'])
