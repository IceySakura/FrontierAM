"""Calibrate and replay ONLY the independent conic add-on pilot on the v3 verifier.

Run with nexus/.venv/bin/python after scripts/seal/experiment_variants.py conic. Both stages use separate
runtime locks, stores and brokered grade jobs. No formal submissions, cases, seals or scores are modified.
"""
import argparse
import ast
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.experiment_panel import panel, read
from scripts.seal.experiment_variants import fingerprint, home, sha, verify

BASE = ROOT / '.runtime-conic-v3'
PILOT = home('conic')
WEAK = ROOT / 'tasks/conic/references/weak-highs'


def write(path, value):
    # Never write through a link to a sealed package.
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def budgets(rows):
    limits = {}
    for row in rows:
        case = row['case_id']
        times = row['elapsed_seconds']
        if isinstance(times, str):
            times = ast.literal_eval(times)
        if case in limits or len(times) != 3 or not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError('invalid calibration repeats')
        limits[case] = round(min(300., max(1., 1.2 * max(times))), 6) if row['success'] else 18.
    return limits


def prepare(stage, limits=None):
    lock = verify('conic', ('pilot',))
    runtime = read(BASE / 'runtime-lock.json')
    profile = read(BASE / 'conic-profile.json')
    if sha(BASE / 'conic-profile.json') != runtime['profile_sha256']:
        raise ValueError('base conic profile drift')
    cases = read(PILOT / 'pilot/manifest.json')['instances']
    if limits is not None:
        if set(limits) != {c['id'] for c in cases}:
            raise ValueError('reference did not cover the entire add-on')
        for c in cases:
            c['time_limit_seconds'] = limits[c['id']]
    dest = PILOT / stage
    freeze = {'base': sha(BASE / 'runtime-lock.json'), 'pool': lock['pools']['pilot'], 'limits': limits}
    if dest.exists():
        if read(dest / 'freeze.json') != freeze:
            raise ValueError(f'{stage}: stale freeze')
        return
    with tempfile.TemporaryDirectory(dir=PILOT) as tmp:
        new = Path(tmp) / 'runtime'
        task = new / 'task'
        old = Path(profile['task_root'])
        # Retain the original verifier, checker, calibration history and workspace. Do not send the board's
        # inputs to an add-on run. Only the new 120 inputs belong to this isolated pilot manifest.
        def ignore(folder, names):
            return ['inputs'] if Path(folder) == old / 'tests/private/data' else ['__pycache__']

        shutil.copytree(old, task, ignore=ignore, copy_function=os.link, symlinks=True)
        directory = task / 'tests/private'
        shutil.copytree(PILOT / 'pilot/inputs', directory / 'data/inputs')
        manifest = directory / 'data/manifest.json'
        content = read(manifest)
        content.update(instances=cases, source_manifest_sha256=sha(PILOT / 'pilot/manifest.json'))
        write(manifest, content)
        anchor = directory / 'score-anchor.json'
        # Pilot mode returns per-case acceptance only. The old p_B must not be used to score this subset.
        write(anchor, {**read(anchor), 'evaluation_manifest_sha256': sha(manifest),
                       'runtime_recalibrated': False, 'calibration_status': 'unscored_addon_pilot'})
        package = directory / 'package-lock.json'
        data = read(package)
        data['files'] = {k: v for k, v in data['files'].items() if not k.startswith('private/data/inputs/')}
        data['hidden_input_count'] = len(cases)
        locked = {k: v for k, v in profile['locked_files'].items() if not k.startswith('tests/private/data/inputs/')}
        for path in [manifest, anchor, *(directory / 'data' / c['path'] for c in cases)]:
            key = str(path.relative_to(task / 'tests'))
            digest = sha(path)
            data['files'][key] = {'sha256': digest, 'size_bytes': path.stat().st_size}
            locked[f'tests/{key}'] = digest
        write(package, data)
        locked['tests/private/package-lock.json'] = sha(package)
        profile.update(task_root=str(dest / 'task'), locked_files=locked, case_ids=[c['id'] for c in cases[:20]],
                       selection_method='first 20 shuffled pilot ids; full evaluation uses explicit shard ids',
                       v63={'derived_from': BASE.name, 'instances': len(cases), 'stage': stage})
        profile.pop('manifest_override', None)
        write(new / 'conic-profile.json', profile)
        runtime.update(profile_path=str(dest / 'conic-profile.json'), profile_sha256=sha(new / 'conic-profile.json'))
        write(new / 'runtime-lock.json', runtime)
        write(new / 'freeze.json', freeze)
        (new / 'nexus').symlink_to(BASE / 'nexus', target_is_directory=True)
        (new / 'READY').touch()
        new.rename(dest)


def evaluate(stage, workers):
    from arena.cli import context, run_workers
    from arena.store import Store
    from arena.tasks import TASKS, tar_directory

    _, _, runtime = context()
    task = TASKS['conic']
    dest = PILOT / stage
    if runtime['profile_path'] != str(dest / 'conic-profile.json'):
        raise ValueError('not the add-on runtime')
    task.assets(runtime).verify_private_data()
    cases = task.suite(runtime)
    expected = [c['id'] for c in cases]
    store = Store(dest / 'store')
    sources = {'strong': Path(runtime['conic_reference_root'])}
    if stage == 'replay':
        sources['weak'] = WEAK
        sources.update((k, path) for k, path, _ in panel('conic'))
    jobs = {}
    index = dest / 'index.json'
    results = read(index) if index.exists() else {}
    for label, source in sources.items():
        if source is None:
            results[label] = {'status': 'invalid_submission'}
            continue
        digest = fingerprint(source)
        if label in results:
            if results[label]['source'] != digest:
                raise ValueError(f'{label}: source changed')
            continue
        sub, folder = store.new_submission('conic', {'label': label, 'origin': 'addon-pilot'})
        archive = folder / 'source.tar'
        if source.is_dir():
            tar_directory(source, archive)
        else:
            shutil.copyfile(source, archive)
        store.update_submission(sub, status='frozen', source_sha256=sha(archive))
        job = store.enqueue(sub, kind='shard', isolation='shared', note=f'conic add-on {label}',
                            extra={'case_ids': expected, 'suite': f'addon-{label}', 'cap_s': 3600})
        jobs[job] = (label, digest)
    # Grade jobs always re-validate the canonical tar and use the task's own private verifier.
    if jobs:
        run_workers(SimpleNamespace(store=store.root, workers=workers, drain=True), job_ids=list(jobs))
    missing = []
    for job, (label, digest) in jobs.items():
        path = store.result_dir(job) / 'grade/metrics.json'
        metrics = read(path) if path.is_file() else {}
        rows = metrics.get('cases', [])
        if (not (store.root / 'jobs/done' / f'{job}.json').exists()
                or (metrics.get('raw') or {}).get('exit_status') != 'finished'
                or len(rows) != len(expected) or {r['case_id'] for r in rows} != set(expected)
                or any(type(r['success']) is not bool for r in rows)):
            missing.append((label, job))
            continue
        results[label] = {'job': job, 'source': digest, 'status': 'ok', 'cases': rows,
                          'successes': sum(r['success'] for r in rows)}
    write(index, results)
    if missing:
        raise RuntimeError(f'unmeasured, inspect jobs: {missing}')
    print(stage, {k: v.get('successes', v['status']) for k, v in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=1)
    parser.add_argument('--stage', choices=['calibration', 'replay'])
    args = parser.parse_args()
    if args.stage:
        evaluate(args.stage, args.workers)
        return
    with (PILOT / 'grade.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        limits = None
        for stage in ('calibration', 'replay'):
            prepare(stage, limits)
            env = {**os.environ, 'FRONTIERAM_RUNTIME': str(PILOT / stage), 'PYTHONPATH': str(ROOT)}
            subprocess.run([sys.executable, __file__, '--stage', stage, '--workers', str(args.workers)],
                           check=True, cwd=ROOT, env=env)
            if stage == 'calibration':
                limits = budgets(read(PILOT / stage / 'index.json')['strong']['cases'])


if __name__ == '__main__':
    main()
