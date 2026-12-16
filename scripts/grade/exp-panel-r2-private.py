"""Exponential panel r2 (tasks/exponential/references/r2): each re-tuned or new member measured on the 74 private cases
exactly like a formal candidate (store-v63, exponential-v3 suite, 7 shards, 3 repeats per case, shared isolation, the
candidates' 3600 s shard cap), one member at a time. Suite ids go to var/stores/store/reruns/exp-panel-r2.json, which
scripts/rounds/exp-panel-r2-rescore.py reads.

With --r3, measure only the new rational member. Leave the r2 measurements in place.
Usage: PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal exp-panel-r2-private.py [--r3]"""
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
    RECORD.write_text(json.dumps(record, indent=1) + '\n')


def main(version='r2') -> None:
    import arena.tasks  # noqa: F401
    from arena.cli import cmd_suite, run_workers
    from arena.runtime import load_runtime
    from arena.store import Store
    from arena.tasks import TASKS, tar_directory

    task, store, runtime = TASKS['exponential-v3'], Store(STORE), load_runtime()
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    for member in MEMBERS:
        if record.get(member, {}).get('done'):
            continue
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
        big = (directory / 'source.tar').stat().st_size > BIG
        threads = []
        for shard in suite['shards']:
            args = Namespace(store=STORE, drain=True, task=[task.name], workers=1)
            thread = threading.Thread(target=run_workers, args=(args,), kwargs={'job_ids': [shard['job']]})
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
    parser.add_argument('--r3', action='store_true')
    args = parser.parse_args()
    if args.r3:
        RECORD = RECORD.with_name('exp-panel-r3.json')
        SOURCES = ROOT / 'tasks/exponential/references/r3'
        MEMBERS = ['rational']
    main('r3' if args.r3 else 'r2')
