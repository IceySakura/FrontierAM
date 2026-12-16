"""Run the public-selected references on brokered grading cores, before switching any scores.

FRONTIERAM_RUNTIME=$PWD/.runtime-recal nexus/.venv/bin/python scripts/grade/experiment_references.py \
    continuum-v2 | continuum-v3 | continuum-v4-coupled | fluorescence-v3
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.cli import context, enqueue_reference, placement_for, run_workers
from arena.public_v63 import PUBLIC, _rows, raw_error
from arena.store import Store, write_json
from arena.tasks import TASKS
from scripts.grade.experiment_panel import read
from scripts.grade.experiment_replay import driver, errors
from scripts.seal.experiment_challenges import directory
from scripts.seal.experiment_variants import home

CONTINUUM = 'continuum-estimation'
R4 = ROOT / 'tasks/continuum-estimation/references/r4'
VARIANTS = {
    'continuum-v3': (CONTINUUM, R4 / 'source-v3', 'r4'),
    'continuum-v4-coupled': (CONTINUUM, directory(CONTINUUM, 'coupled') / 'controls/tuned-r4', 'tuned-validation'),
    'fluorescence-v3': ('fluorescence-deconvolution', ROOT / 'var/raw/fluorescence-v3-fast/source', 'r4-fast'),
}


def continuum_v2():
    """Normal reference jobs with no activation. Public and private stores keep their existing baselines."""
    _, _, runtime = context()
    base = TASKS['continuum-estimation-v2']
    refs = dict(base.spec['references'], strong='repo:tasks/continuum-estimation/references/r4/source')
    task = type(base)(dict(base.spec, references=refs))
    output = home(CONTINUUM) / 'controls/parent-r4'
    output.mkdir(parents=True, exist_ok=True)
    for split, n, folder in [('feedback', 128, PUBLIC[task.name]['store']), ('scored', 256, ROOT / 'var/stores/store-v63')]:
        if split == 'feedback':
            os.environ.update(PUBLIC[task.name]['env'])
        else:
            os.environ.pop('FRONTIERAM_CONTINUUM_V2_DATA', None)
        store = Store(folder)
        old = store.active_baseline(task.name)
        if not old:
            raise ValueError('missing incumbent baseline')
        job = enqueue_reference(store, runtime, task, kind='baseline', note='r4 measurement', isolation='shared')
        run_workers(SimpleNamespace(store=folder, workers=1, drain=True), job_ids=[job])
        result = read(store.result_dir(job) / 'result.json')
        baseline = read(store.baseline_root(task.name) / result['submission'] / 'baseline.json')
        parts = baseline['metrics']['parts']
        if not baseline['qualified'] or any(v['cases'] != n or v['data'] != split for v in parts.values()):
            raise RuntimeError(f'{split}: incomplete baseline job {job}: {baseline["reason"]}')
        summary = dict(job=job, slot=baseline['slot'], cases=n, previous=old['id'], baseline=baseline['id'],
                       old_W=old['metrics']['parts']['strong']['raw_error'], U=parts['weak']['raw_error'],
                       W=parts['strong']['raw_error'], max_s=parts['strong']['max_wall_s'])
        if split == 'feedback':
            # Earlier public calibrations could update the feedback file without moving ACTIVE.
            previous = read(folder / 'public-baselines' / f'{task.name}.json')
            summary.update(old_W=previous['strong_raw'], previous_job=previous['job'])
        print(split, summary, flush=True)
        write_json(output / f'{split}.json', summary)
        if summary['max_s'] > 48:
            raise RuntimeError('r4 exceeds the resource reserve')
        if split == 'feedback':
            record = {'shards': [{'job': job}]}
            rows = {w: _rows(task, store, record, {}, w) for w in ('weak', 'strong')}
            public = dict(task=task.name, job=job, slot=baseline['slot'], created_utc=baseline['created_utc'],
                          provisional=False, reference_version='r4', **rows)
            for w, data in rows.items():
                public[f'{w}_raw'] = raw_error(task.name, data)
            write_json(output / 'public-baseline.json', public)


def alternate(name):
    family, source, version = VARIANTS[name]
    layout, broker, _ = context()
    challenge = 'coupled' if name == 'continuum-v4-coupled' else None
    if challenge:
        public = read(R4 / 'data/replay-v4-coupled.json')
        winner = read(R4 / 'data/round2-v4-coupled.json')['selected']
        if (public['valid'] != 168 or public['max_wall_s'] > 48 or public['R'] >= public['W']
                or public['round2_id'] != winner['id'] or read(source / 'config.json') != winner['config']):
            raise ValueError('no qualifying public winner')
    dest = directory(family, challenge) / 'controls' / version
    dest.mkdir(parents=True, exist_ok=True)
    for split in (('pilot',) if challenge else ('feedback', 'pilot')):
        if challenge and (dest / f'{split}.json').exists():
            raise ValueError('independent validation already measured')
        task = driver(family, split, challenge=challenge)
        with broker.acquire('grade', task.grade_memory, f'{name} {version} {split}') as lease:
            part = task.run_grader(source, dest / split, placement_for(lease, layout))
        print(name, split, {k: part.get(k) for k in ('status', 'cases', 'raw_error', 'max_wall_s', 'reason')}, flush=True)
        if part['status'] != 'ok':
            raise RuntimeError(part.get('reason') or part['status'])
        if split == 'pilot':
            part['losses'] = errors(family, part, dest / split, challenge=challenge)
            if name == 'fluorescence-v3':
                control = read(home(family) / 'replay/strong.json')['losses']
                part['max_case_delta'] = max(abs(value - control[k]) for k, value in part['losses'].items())
                print('maximum capped nMSE change', part['max_case_delta'])
        write_json(dest / f'{split}.json', part)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['continuum-v2', *VARIANTS])
    args = parser.parse_args()
    if args.target == 'continuum-v2':
        continuum_v2()
    else:
        alternate(args.target)
