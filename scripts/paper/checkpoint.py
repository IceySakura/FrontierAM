"""Save the active experiment cohorts without switching the board or running any model.

Run once, or pass --after with the PIDs of already-launched round controllers
to checkpoint as each one finishes. No timer, polling or persistent service.
Only --sync writes to the private GitHub project; this never publishes the worktree.
"""
import argparse
import fcntl
import json
import os
import select
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCKS = ROOT / 'var/stores/store/reruns'
PY = ROOT / '.venv-ops/bin/python'
EVIDENCE = ROOT / 'var/paper/evaluations'


@contextmanager
def lock(name):
    with (LOCKS / name).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def latest_cutoff():
    # Include work that finished while the preceding scan was running.
    return max(json.loads((p / 'manifest.json').read_bytes())['started_utc']
               for p in [EVIDENCE, *EVIDENCE.glob('delta-*')] if (p / 'checks/manifest.json').is_file())


def run(*args, env=None):
    subprocess.run(args, cwd=ROOT, check=True, env=env)


def stage():
    if not os.environ.get('LEASE_CPUSET'):
        raise RuntimeError('requires a pinned lease')
    with lock('publish.lock'):
        run(ROOT / 'nexus/.venv/bin/python', '-c',
            'import runpy; runpy.run_path("scripts/analyze/scale-curves.py")["collect"]()')
        run(PY, 'scripts/paper/round_status.py')
    run(PY, 'scripts/paper/traces.py')
    run(PY, 'scripts/paper/traces.py', '--verify', '--clear-numeric')
    run(PY, 'scripts/paper/submissions.py', 'export')
    run(PY, 'scripts/paper/evaluations.py', '--since', latest_cutoff())
    run(PY, 'scripts/paper/bundles.py', 'private')


def checkpoint(args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT), FRONTIERAM_LOCAL_ONLY='1',
               FRONTIERAM_RUNTIME=str(ROOT / '.runtime-recal'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    for key in ('GH_TOKEN', 'GITHUB_TOKEN'):
        env.pop(key, None)
    with lock('paper-checkpoint.lock'):
        run(PY, 'scripts/ops/with_lease.py', '--kind', args.kind, '--pin', '--timeout', '43200',
            '--memory-gib', '2', '--label', 'paper checkpoint', '--', PY, __file__, '--stage', env=env)
        if args.sync:
            with lock('databack.lock'):
                github = dict(os.environ, GH_PROMPT_DISABLED='1', PYTHONDONTWRITEBYTECODE='1')
                if args.token_file:
                    github['GH_TOKEN'] = args.token_file.read_text().strip()
                run(sys.executable, '-u', 'scripts/ops/databack.py', '--with', 'experiment',
                    '--with', 'dual', '--with', 'paper', env=github)


def on_finish(args):
    waiting = {}
    for pid in set(args.after):
        try:
            waiting[os.pidfd_open(pid)] = pid
        except ProcessLookupError:
            pass
    if len(waiting) < len(set(args.after)) or not args.after:
        checkpoint(args)
    while waiting:
        done, _, _ = select.select(list(waiting), [], [])
        for fd in done:
            print(f'Round {waiting.pop(fd)} ended; saving available results, including failures', flush=True)
            os.close(fd)
        checkpoint(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after', type=int, nargs='+', default=[])
    parser.add_argument('--kind', choices=('dev', 'grade'), default='dev',
                        help='Use a shared non-priority grade slot when development slots are saturated')
    parser.add_argument('--sync', action='store_true')
    parser.add_argument('--token-file', type=Path, help='Optional path to the GitHub CLI token, never its contents')
    parser.add_argument('--stage', action='store_true', help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.stage:
        stage()
    else:
        on_finish(options)
