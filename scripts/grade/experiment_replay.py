"""Isolated pilot replay on existing task images, controls and frozen v6.3 submissions.

FRONTIERAM_RUNTIME=$PWD/.runtime-recal nexus/.venv/bin/python scripts/grade/experiment_replay.py FAMILY
No development, publication or writes to the official stores. conic has its own verifier (conic_addon.py).
"""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena import machine
from arena.cli import context, placement_for
from arena.store import write_json
from arena.tasks import TASKS, Placement
from scripts.grade.experiment_panel import panel, read
from scripts.seal.experiment_variants import PLANS, fingerprint, home, sha, source, verify


def driver(family):
    """Bind a *new* instance to the pilot paths and hashes. Never patch the registered task or its globals."""
    base = TASKS[f'{family}-{PLANS[family][0]}']
    lock = verify(family, ('pilot',))
    pool = home(family) / 'pilot'
    if family == 'blackbox-cubature':
        which = 'public'
        paths = {'oracle': source(family).parents[1] / 'grader/oracle.py', 'public': pool / 'cases.json'}
        hashes = {k: sha(p) for k, p in paths.items()}
    else:
        which = 'feedback'
        paths = {'feedback': pool, 'scored': pool}
        hashes = {which: lock['pools']['pilot']['sha256']}
    frozen = {**base.lock(), 'data': {k: str(v) for k, v in paths.items()}, 'data_sha256': hashes,
              'cases': {which: lock['pools']['pilot']['count']}}

    class Pilot(type(base)):
        case_paths = paths

        def data_set(self):
            return which

        def lock(self):
            return frozen

    return Pilot(base.spec)


def errors(family, part, out):
    """One loss per expected case. Use exactly the parent task's cap, including before computing paired gains."""
    if family == 'continuum-estimation':
        rows = read(out / 'summary.json')['per_case']
        values = {r['case_id']: 12 + math.log10(r['loss']) for r in rows}
    elif family == 'fluorescence-deconvolution':
        rows = read(out / 'records.json')
        values = {r['case_id']: min(1., r['nmse']) for r in rows}
    else:
        rows = part['rows']
        if any(not r['ok'] or r['queries'] > 2048 for r in rows):
            raise ValueError('unreported oracle failure')
        values = {r['id']: min(0., max(-15., r['log10_rel_error'])) for r in rows}
    if (len(rows) != len(values) or set(values) != set(read(home(family) / 'pilot-labels.json'))
            or not all(math.isfinite(x) for x in values.values())):
        raise ValueError('incomplete or non-finite pilot output')
    if family != 'blackbox-cubature' and not math.isclose(
            math.fsum(values.values()) / len(rows), part['raw_error'], abs_tol=1e-10):
        raise ValueError('case losses disagree with the grader')
    return values


def sources(family, task):
    for key in ('weak', 'strong'):
        yield key, task.reference_dir(key)
    for label, archive, _ in panel(family):
        yield label, archive


def worker(family, label, placement):
    _, broker, runtime = context()
    if not any(r['slot'] == placement.slot and r['owner'] == f'pilot {family} {label}' for r in broker.leases()):
        raise RuntimeError('no corresponding grade lease')
    task = driver(family)
    src = dict(sources(family, task))[label]
    folder = home(family) / 'replay'
    key = {'archive_sha256': fingerprint(src) if src else None, 'pilot_lock': sha(home(family) / 'lock.json'),
           'image': task.lock()['image']['id'], 'runtime': runtime['lock_sha256']}
    result = folder / f'{label}.json'
    if result.exists():
        if read(result)['freeze'] != key:
            raise ValueError(f'{label}: stale cached pilot')
        return
    if src is None:
        record = {'status': 'invalid_submission', 'reason': 'no valid submission at freeze'}
    else:
        with tempfile.TemporaryDirectory(dir=folder, prefix=label + '-') as tmp:
            work = Path(tmp)
            if src.is_file():
                task.stage(runtime, src, work / 'staged')
                src = work / 'staged/source'
            part = task.run_grader(src, work / 'grade', placement)
            if part['status'] not in ('ok', 'submission_failure'):
                raise RuntimeError(f'{family}/{label}: unmeasured ({part.get("reason")})')
            record = {k: part.get(k) for k in ('status', 'failures', 'max_wall_s', 'cases', 'reason')}
            if part['status'] == 'ok':
                record['losses'] = errors(family, part, work / 'grade')
            elif label in ('weak', 'strong'):
                raise RuntimeError(f'{family}/{label}: invalid reference ({part.get("reason")})')
    write_json(result, {'freeze': key, 'slot': placement.slot, **record})
    print(json.dumps({'family': family, 'label': label, **{k: record.get(k) for k in ('status', 'cases', 'max_wall_s')}}),
          flush=True)


def replay(family, controls_only):
    layout, broker, _ = context()
    task = driver(family)
    folder = home(family) / 'replay'
    folder.mkdir(exist_ok=True)
    with (folder / 'replay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for label, _ in sources(family, task):
            if controls_only and label not in ('weak', 'strong'):
                break
            with broker.acquire('grade', task.grade_memory, f'pilot {family} {label}', isolation='shared') as lease:
                place = placement_for(lease, layout)
                # Keep the host side of the oracle on this slot's paired host core, as in arena.cli.run_in_slot.
                command = ['systemd-run', '--scope', '--quiet', '--collect', f'--slice={machine.SLICES["host"]}',
                           '-p', f'AllowedCPUs={lease.host_cpu}', '--', sys.executable, __file__, family,
                           '--worker', label, json.dumps(place.__dict__)]
                subprocess.run(command, check=True, cwd=ROOT, pass_fds=lease.fds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('families', nargs='+', choices=sorted(set(PLANS) - {'conic'}))
    parser.add_argument('--controls-only', action='store_true')
    parser.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.families[0], args.worker[0], Placement(**json.loads(args.worker[1])))
    else:
        for family in args.families:
            replay(family, args.controls_only)


if __name__ == '__main__':
    main()
