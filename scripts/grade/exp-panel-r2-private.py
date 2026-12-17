"""Exponential panel r2 (tasks/exponential/references/r2): each re-tuned or new member measured on the 74 private cases
exactly like a formal candidate (store-v63, exponential-v3 suite, 7 shards, 3 repeats per case, shared isolation, the
candidates' 3600 s shard cap), one member at a time. Suite ids go to var/stores/store/reruns/exp-panel-r2.json, which
scripts/rounds/exp-panel-r2-rescore.py reads.

With --r3, measure only the new rational member. Leave the r2 measurements in place.
With --r4, measure only the publicly selected fused Clenshaw member, one shard at a time.
Usage: PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal exp-panel-r2-private.py [--r3 | --r4]"""
import fcntl
import json
import shutil
import sys
import threading
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
STORE = ROOT / 'var/stores/store-v63'
RECORD = ROOT / 'var/stores/store/reruns/exp-panel-r2.json'
SOURCES = Path('/data/workspace/exp-r2-agent/members')
MEMBERS = ['lanczos-phi', 'chebyshev-r2', 'expokit-r2', 'slepc-r2', 'exputils-r2']
BIG = 200 * 2**20  # every shard unpacks the submission: above this, start the shards 90 s apart (v63-grade.sh)


def save(record: dict) -> None:
    from arena.store import write_json
    write_json(RECORD, record)


def original_suite(record, version, member, task, store, runtime):
    from arena.cli import cmd_suite
    from arena.store import read_json
    from arena.tasks import tar_directory

    if member in record:
        prior = record[member]
        suite = read_json(STORE / 'suites' / (prior['suite'] + '.json'))
        if (suite['task'] != task.name or suite['submission'] != prior['submission']
                or len(suite['shards']) != 7 or sum(s['cases'] for s in suite['shards']) != 74):
            raise ValueError('unrecognized interrupted measurement')
        return suite
    submission, directory = store.new_submission(task.name, {'origin': f'exponential panel {version} member', 'label': member})
    tar_directory(SOURCES / member, directory / 'incoming.tar')
    stage = directory / 'stage'
    task.stage(runtime, directory / 'incoming.tar', stage)
    shutil.move(stage / 'source.tar', directory / 'source.tar')
    shutil.move(stage / 'source_manifest.json', directory / 'source_manifest.json')
    shutil.rmtree(stage)
    (directory / 'incoming.tar').unlink()
    store.update_submission(submission, status='frozen')
    suite = cmd_suite(Namespace(store=STORE, task=task.name, shards=7, slots=None, isolation='shared', hold=False,
                                cases=None, reference=False, submission=submission, priority=False, cap_s=3600))
    record[member] = {'submission': submission, 'suite': suite['id'], 'started': time.strftime('%FT%T')}
    save(record)
    return suite


def main(version='r2') -> None:
    from arena.cli import run_workers
    from arena.runtime import load_runtime
    from arena.store import Store, read_json
    from arena.tasks import TASKS

    task, store, runtime = TASKS['exponential-v3'], Store(STORE), load_runtime()
    if len(task.cases()) != 74 or task.lock().get('repeats', 3) != 3:
        raise ValueError('private exponential seal required')
    if version == 'r4':
        pub = read_json(ROOT / 'var/raw/exp-panel-r4/feedback/fused-cheb.json')
        if (pub['status'] != 'ok' or pub['missing_shards'] or pub['valid'] != 43
                or pub['cases'] != 43 or pub['label'] != 'fused-cheb'):
            raise ValueError('registered public measurement incomplete')
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    for member in MEMBERS:
        if record.get(member, {}).get('done'):
            continue
        suite = original_suite(record, version, member, task, store, runtime)
        args = Namespace(store=STORE, drain=True, task=[task.name], workers=1)
        jobs = [shard['job'] for shard in suite['shards']]
        if version == 'r4':
            run_workers(args, job_ids=jobs)
        else:
            big = (STORE / 'submissions' / suite['submission'] / 'source.tar').stat().st_size > BIG
            threads = []
            for job in jobs:
                thread = threading.Thread(target=run_workers, args=(args,), kwargs={'job_ids': [job]})
                thread.start()
                threads.append(thread)
                if big:
                    time.sleep(90)
            for thread in threads:
                thread.join()
        missing = [s['job'] for s in suite['shards'] if not (STORE / 'jobs/done' / (s['job'] + '.json')).is_file()]
        record[member].update(done=not missing, missing=missing, finished=time.strftime('%FT%T'))
        save(record)
        if missing:
            raise SystemExit(f'{member}: {len(missing)} shards unmeasured')
        print(json.dumps({'event': 'member_measured', 'member': member, **record[member]}), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument('--r3', action='store_true')
    version.add_argument('--r4', action='store_true')
    parser.add_argument('--after', type=int, help='PID of the single public feedback measurement')
    args = parser.parse_args()
    if args.after:
        from scripts.rounds.board_revision import wait_for
        wait_for([args.after])
    if args.r3:
        RECORD = RECORD.with_name('exp-panel-r3.json')
        SOURCES = ROOT / 'tasks/exponential/references/r3'
        MEMBERS = ['rational']
    elif args.r4:
        RECORD = RECORD.with_name('exp-panel-r4.json')
        SOURCES = ROOT / 'tasks/exponential/references/r4'
        MEMBERS = ['fused-cheb']
    with RECORD.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main('r4' if args.r4 else 'r3' if args.r3 else 'r2')
