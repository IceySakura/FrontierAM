"""Isolated pilot replay on existing task images, controls and frozen v6.3 submissions.

FRONTIERAM_RUNTIME=$PWD/.runtime-recal nexus/.venv/bin/python scripts/grade/experiment_replay.py FAMILY
Add --setting single to process that half concurrently with an existing iterative-first queue.
Use --challenge for the second, independently drawn study and the archived pre-repair cohort.
No development, publication or writes to the official stores. conic has its own verifier (conic_addon.py).
"""
import argparse
import fcntl
import json
import math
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
from scripts.grade.experiment_panel import MODELS, SETTINGS, panel, read
from scripts.seal.experiment_challenges import STUDIES, arm_options, directory
from scripts.seal.experiment_variants import PLANS, sha, source


def driver(family, split='pilot', *, challenge=False):
    """Use the original grading image on a candidate's pilot or reference feedback pool."""
    if split not in ('feedback', 'pilot') or (challenge and split != 'pilot'):
        raise ValueError('invalid replay partition')
    base = TASKS[f'{family}-{PLANS[family][0]}']
    root = directory(family, challenge)
    lock = read(root / 'lock.json')
    pool = root / split
    if family == 'blackbox-cubature':
        which = 'public'
        private = (ROOT / 'tasks' / family / 'versions' / STUDIES[family][0] / 'data/private'
                   if challenge else source(family).parents[1])
        paths = {'oracle': private / 'grader/oracle.py', 'public': pool / 'cases.json'}
        hashes = {k: sha(p) for k, p in paths.items()}
    else:
        which = 'feedback'
        paths = {'feedback': pool, 'scored': pool}
        hashes = {which: lock['pools'][split]['sha256']}
    frozen = {**base.lock(), 'data': {k: str(v) for k, v in paths.items()}, 'data_sha256': hashes,
              'cases': {which: lock['pools'][split]['count']}}

    class Pilot(type(base)):
        case_paths = paths

        def data_set(self):
            return which

        def lock(self):
            return frozen

    return Pilot(base.spec)


def errors(family, part, out, *, challenge=False):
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
    root = directory(family, challenge)
    if (len(rows) != len(values) or set(values) != set(read(root / 'pilot-labels.json'))
            or not all(math.isfinite(x) for x in values.values())):
        raise ValueError('incomplete or non-finite pilot output')
    if family != 'blackbox-cubature' and not math.isclose(
            math.fsum(values.values()) / len(rows), part['raw_error'], abs_tol=1e-10):
        raise ValueError('case losses disagree with the grader')
    return values


def labels(controls_only=False, setting=None):
    if setting is None:
        yield from ('weak', 'strong')
    if not controls_only:
        for mode in ([setting] if setting else SETTINGS):
            for model in MODELS:
                yield f'{model}-{mode}'


def worker(family, label, placement, challenge):
    _, broker, runtime = context()
    if not any(r['slot'] == placement.slot and r['owner'] == f'pilot {family} {label}' for r in broker.leases()):
        raise RuntimeError('no corresponding grade lease')
    folder = directory(family, challenge) / 'replay'
    # A second queue can pick up singles while the first is still on iteratives.
    with (folder / f'{label}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        measure(family, label, placement, runtime, folder, challenge)


def measure(family, label, placement, runtime, folder, challenge):
    result = folder / f'{label}.json'
    if result.exists():
        return
    task = driver(family, challenge=challenge)
    if label in ('weak', 'strong'):
        src = task.reference_dir(label)
        submission = label
    else:
        snapshot = folder.parent / 'frozen-panel.json' if challenge else None
        (_, src, row), = panel(family, label, snapshot=snapshot)
        submission = row['submission']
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
                record['losses'] = errors(family, part, work / 'grade', challenge=challenge)
            elif label in ('weak', 'strong'):
                raise RuntimeError(f'{family}/{label}: invalid reference ({part.get("reason")})')
    write_json(result, {'submission': submission, 'slot': placement.slot, **record})
    print(json.dumps({'family': family, 'label': label, **{k: record.get(k) for k in ('status', 'cases', 'max_wall_s')}}),
          flush=True)


def check_challenge_controls(family, task, folder):
    expected = set(read(folder.parent / 'pilot-labels.json'))
    results = [read(folder / f'{name}.json') for name in ('weak', 'strong')]
    limit = .8 * task.spec['case_limit_s']
    if any(r['status'] != 'ok' or r['max_wall_s'] > limit or set(r['losses']) != expected for r in results):
        raise ValueError('control coverage or reserve missing; no panel replay')
    weak, strong = (r['losses'] for r in results)
    advantage = [weak[key] - strong[key] for key in expected]
    if family == 'blackbox-cubature':
        # Four equally populated dimensions; this is -G0.
        advantage = [max(-2., min(2., x)) for x in advantage]
    if not all(map(math.isfinite, advantage)) or math.fsum(advantage) <= 0:
        raise ValueError('no reference advantage; no panel replay')
    print(f'{folder.parent.name}: control advantage {math.fsum(advantage)/len(expected):.8f}', flush=True)


def replay(family, controls_only, setting=None, *, challenge=False):
    layout, broker, _ = context()
    task = TASKS[f'{family}-{PLANS[family][0]}']
    folder = directory(family, challenge) / 'replay'
    folder.mkdir(exist_ok=True)
    if challenge == 'coupled' and not read(folder.parent / 'comparison-screen.json')['screen_pass']:
        raise ValueError('the coupled distribution did not pass its predeclared public screen')
    if challenge and setting and not all((folder / f'{x}.json').exists() for x in ('weak', 'strong')):
        raise ValueError('measure both controls before replaying the challenge panel')
    arm = '--coupled' if challenge == 'coupled' else '--challenge'
    with (folder / f'{setting or "replay"}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checked = False
        for label in labels(controls_only, setting):
            if challenge and label not in ('weak', 'strong') and not checked:
                check_challenge_controls(family, task, folder)
                checked = True
            if (folder / f'{label}.json').exists():
                continue
            with broker.acquire('grade', task.grade_memory, f'pilot {family} {label}', isolation='shared') as lease:
                place = placement_for(lease, layout)
                # Keep the host side of the oracle on this slot's paired host core, as in arena.cli.run_in_slot.
                command = ['systemd-run', '--scope', '--quiet', '--collect', f'--slice={machine.SLICES["host"]}',
                           '-p', f'AllowedCPUs={lease.host_cpu}', '--', sys.executable, __file__, family,
                           *([arm] if challenge else []),
                           '--worker', label, json.dumps(place.__dict__)]
                subprocess.run(command, check=True, cwd=ROOT, pass_fds=lease.fds)
        if challenge and controls_only:
            check_challenge_controls(family, task, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('families', nargs='+', choices=sorted(set(PLANS) - {'conic'}))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--controls-only', action='store_true')
    scope.add_argument('--setting', choices=SETTINGS)
    arm_options(parser)
    parser.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.challenge and not set(args.families) <= STUDIES.keys():
        parser.error('no second-round study for this family')
    if args.worker:
        worker(args.families[0], args.worker[0], Placement(**json.loads(args.worker[1])), args.challenge)
    else:
        for family in args.families:
            replay(family, args.controls_only, args.setting, challenge=args.challenge)


if __name__ == '__main__':
    main()
