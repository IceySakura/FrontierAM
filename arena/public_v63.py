"""Protocol v6.3 public-set evaluation: grade one source tree on a task's public set on one grade slot.

Every test of an iterative attempt runs as one priority job on one grade slot (the first free one; tests go ahead of
held-out grading, arena/slots.py), in the task's public store, through the same staging and grader as formal grading. The task adapter below turns the
grader's per-case output into feedback rows (arena/feedback.py); the reference rows come from the public baseline
measured once per task (`bench public-baseline-v63`), and the public score uses the task's final mapping anchored on
it. Nothing here reads held-out data.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time

from argparse import Namespace
from pathlib import Path

from . import feedback
from .operator_tasks import score_100
from .public_eval import _harvest_conic, conic_rows, conic_score, exp2_parts
from .store import Store, read_json, utc, write_json
from .tasks import TASKS, tar_directory

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'var/stores/store-public-v63'
# Public data switches (the graders read them at grading time) and the store each task's public grading uses.
PUBLIC = {
    # conic v3 (scripts/seal/prepare_conic_v3.py): the public-feedback runtime holds a subset of the v2 public cases,
    # so the v2 public reference measurement in the same store anchors it.
    'conic': {'family': 'conic', 'store': ROOT / 'var/stores/store-public-conic',
              'env': {'FRONTIERAM_RUNTIME': str(ROOT / '.runtime-conic-v3-public')}},
    'conic-v4': {'family': 'conic', 'store': ROOT / 'var/stores/store-public-conic-v4',
                 'env': {'FRONTIERAM_RUNTIME': str(ROOT / '.runtime-conic-v4-public')}},
    'exponential-v2': {'family': 'exponential', 'store': ROOT / 'var/stores/store-public-exp2',
                       'env': {'FRONTIERAM_EXP2_SEAL': str(ROOT / '.runtime-exp2-public')}},
    # Same public cases (a subset) and panel as v2, so the v2 public panel measurement is the reference.
    'exponential-v3': {'family': 'exponential', 'store': ROOT / 'var/stores/store-public-exp2', 'baseline_task': 'exponential-v2',
                       'env': {'FRONTIERAM_EXP3_SEAL': str(ROOT / '.runtime-exp3-public')}},
    # v3.1 = v3's program part plus a theory part; the test feedback grades the program exactly as v3.
    'exponential-v3.1': {'family': 'exponential', 'store': ROOT / 'var/stores/store-public-exp2', 'baseline_task': 'exponential-v2',
                         'env': {'FRONTIERAM_EXP3_SEAL': str(ROOT / '.runtime-exp3-public')}},
    'exponential-dual-v2': {'family': 'exponential', 'store': ROOT / 'var/stores/store-public-exp2', 'baseline_task': 'exponential-v2',
                            'env': {'FRONTIERAM_EXP3_SEAL': str(ROOT / '.runtime-exp3-public')}},
    'galaxy-gravity-v2': {'family': 'galaxy-gravity', 'store': STORE, 'env': {'FRONTIERAM_GALAXY_DATA': 'public'}},
    'galaxy-gravity-v3': {'family': 'galaxy-gravity', 'store': STORE, 'env': {'FRONTIERAM_GALAXY_DATA': 'public'}},
    'galaxy-gravity-v4': {'family': 'galaxy-gravity', 'store': STORE, 'env': {'FRONTIERAM_GALAXY_DATA': 'public'}},
    'polarization-demosaicking': {'family': 'polarization-demosaicking', 'store': STORE,
                                  'env': {'FRONTIERAM_POLAR_DATA': 'wen'}},
    'polarization-demosaicking-v2': {'family': 'polarization-demosaicking', 'store': STORE,
                                     'env': {'FRONTIERAM_POLAR_DATA': 'wen'}},
    # v3: the author's Wen5 development scenes (grade_vnext.py --mode dev); Wen100 is in the formal set.
    'polarization-demosaicking-v3': {'family': 'polarization-demosaicking', 'store': STORE,
                                     'env': {'FRONTIERAM_POLAR_DATA': 'wen'}},
    # v4: the 30 held-out scenes of the model-based task (arena/operator_drivers/polarization_v4.py)
    'polarization-demosaicking-v4': {'family': 'polarization-demosaicking', 'store': STORE,
                                     'env': {'FRONTIERAM_POLAR_V4_DATA': 'feedback'}},
    'blackbox-cubature-v2': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.1': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.2': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.3': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.4': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.5': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.6': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.7': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.8': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v3.9': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    # v4: the 128 held-out feedback instances, independent draws of the scored mixture (operator_drivers/blackbox_cubature_v4.py)
    'blackbox-cubature-v4': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v5': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'blackbox-cubature-v6': {'family': 'blackbox-cubature', 'store': STORE, 'env': {'FRONTIERAM_CUBATURE_DATA': 'public'}},
    'weakly-convex-oracle-v1': {'family': 'weakly-convex-oracle', 'store': STORE, 'env': {'FRONTIERAM_WCO_DATA': 'public'}},
    'weakly-convex-oracle-v2': {'family': 'weakly-convex-oracle', 'store': STORE, 'env': {'FRONTIERAM_WCO_DATA': 'public'}},
    'continuum-estimation': {'family': 'continuum-estimation', 'store': STORE, 'env': {'FRONTIERAM_CONTINUUM_DATA': 'public'}},
    # v2: the 128 held-out feedback cases, independent draws of the scored mixture (arena/operator_drivers/continuum_v2.py)
    'continuum-estimation-v2': {'family': 'continuum-estimation', 'store': STORE,
                                'env': {'FRONTIERAM_CONTINUUM_V2_DATA': 'feedback'}},
    'fluorescence-deconvolution': {'family': 'fluorescence-deconvolution', 'store': STORE, 'env': {'FRONTIERAM_FLUOR_DATA': 'public'}},
    # v2: the 96 held-out feedback cases, independent draws of the scored mixture (arena/operator_drivers/fluorescence_v2.py)
    'fluorescence-deconvolution-v2': {'family': 'fluorescence-deconvolution', 'store': STORE,
                                      'env': {'FRONTIERAM_FLUOR_V2_DATA': 'feedback'}},
    'fluorescence-deconvolution-v3': {'family': 'fluorescence-deconvolution', 'store': STORE,
                                      'env': {'FRONTIERAM_FLUOR_V3_DATA': 'feedback'}},
    # pdhcg-qp has one reference (score 100 p / (1 + g / g_ref)); its public baseline keeps the reference rows as strong.
    'pdhcg-qp-v1': {'family': 'pdhcg-qp', 'store': STORE, 'env': {'FRONTIERAM_QP_DATA': 'public'}},
    'species-tree-v2': {'family': 'species-tree', 'store': STORE, 'env': {'FRONTIERAM_SPECIES_V2_DATA': 'public'}},
    'species-tree-v3': {'family': 'species-tree', 'store': STORE, 'env': {'FRONTIERAM_SPECIES_V2_DATA': 'public'}},
    'trajectory-covariance': {'family': 'trajectory-covariance', 'store': STORE,
                              'env': {'FRONTIERAM_TRAJ_POOL': 'feedback'}},
    'trajectory-covariance-v2': {'family': 'trajectory-covariance', 'store': STORE,
                                 'env': {'FRONTIERAM_TRAJ_POOL': 'feedback'}},
    'ihvp-sequence': {'family': 'ihvp-sequence', 'store': STORE, 'env': {'FRONTIERAM_IHVP_DATA': 'public'}},
    'ihvp-sequence-v2': {'family': 'ihvp-sequence', 'store': STORE, 'env': {'FRONTIERAM_IHVP_DATA': 'public'}},
    'ihvp-sequence-v3': {'family': 'ihvp-sequence', 'store': STORE, 'env': {'FRONTIERAM_IHVP_DATA': 'public'}},
    'ihvp-sequence-v4': {'family': 'ihvp-sequence', 'store': STORE, 'env': {'FRONTIERAM_IHVP_DATA': 'public'}},
    'ihvp-sequence-v5': {'family': 'ihvp-sequence', 'store': STORE, 'env': {'FRONTIERAM_IHVP_DATA': 'public'}},
    'hss-approximation-v1': {'family': 'hss-approximation', 'store': STORE, 'env': {'FRONTIERAM_HSS_DATA': 'public'}},
    'hss-approximation-v2': {'family': 'hss-approximation', 'store': STORE, 'env': {'FRONTIERAM_HSS_DATA': 'public'}},
    'hss-approximation-v3': {'family': 'hss-approximation', 'store': STORE, 'env': {'FRONTIERAM_HSS_DATA': 'public'}},
    'hss-approximation-v4': {'family': 'hss-approximation', 'store': STORE, 'env': {'FRONTIERAM_HSS_DATA': 'public'}},
    'hss-approximation-v5': {'family': 'hss-approximation', 'store': STORE, 'env': {'FRONTIERAM_HSS_DATA': 'public'}},
    'memory-convex-opt-v1': {'family': 'memory-convex-opt', 'store': STORE, 'env': {'FRONTIERAM_MCO_DATA': 'public'}},
    'memory-convex-opt-v2': {'family': 'memory-convex-opt', 'store': STORE, 'env': {'FRONTIERAM_MCO_DATA': 'public'}},
    'memory-convex-opt-v3': {'family': 'memory-convex-opt', 'store': STORE, 'env': {'FRONTIERAM_MCO_DATA': 'public'}},
    'galerkin-amg-v1': {'family': 'galerkin-amg', 'store': STORE, 'env': {'FRONTIERAM_AMG_DATA': 'public'}},
    'galerkin-amg-v2': {'family': 'galerkin-amg', 'store': STORE, 'env': {'FRONTIERAM_AMG_DATA': 'public'}},
    'galerkin-amg-v3': {'family': 'galerkin-amg', 'store': STORE, 'env': {'FRONTIERAM_AMG_DATA': 'public'}},
    'sfm-query-complexity-v1': {'family': 'sfm-query-complexity', 'store': STORE, 'env': {'FRONTIERAM_SFM_DATA': 'public'}},
    'sfm-query-complexity-v2': {'family': 'sfm-query-complexity', 'store': STORE, 'env': {'FRONTIERAM_SFM_DATA': 'public'}},
    'sfm-query-complexity-v3': {'family': 'sfm-query-complexity', 'store': STORE, 'env': {'FRONTIERAM_SFM_DATA': 'public'}},
    'sfm-query-complexity-v4': {'family': 'sfm-query-complexity', 'store': STORE, 'env': {'FRONTIERAM_SFM_DATA': 'public'}},
    'galerkin-amg-v4': {'family': 'galerkin-amg', 'store': STORE, 'env': {'FRONTIERAM_AMG_DATA': 'public'}},
    'hss-approximation-v6': {'family': 'hss-approximation', 'store': STORE, 'env': {'FRONTIERAM_HSS_DATA': 'public'}},
    'sfm-query-complexity-v5': {'family': 'sfm-query-complexity', 'store': STORE, 'env': {'FRONTIERAM_SFM_DATA': 'public'}},
    'sfm-query-complexity-v6': {'family': 'sfm-query-complexity', 'store': STORE, 'env': {'FRONTIERAM_SFM_DATA': 'public'}},
    'memory-convex-opt-v4': {'family': 'memory-convex-opt', 'store': STORE, 'env': {'FRONTIERAM_MCO_DATA': 'public'}},
}
SUITE_FAMILIES = ('conic', 'exponential')


def family(task: str) -> str:
    return PUBLIC[task]['family']


def config(task: str) -> dict:
    """The task's feedback declaration: its task.json `feedback`, else tasks/<family>/meta.json (v63_data.feedback)."""
    spec = getattr(TASKS.get(task), 'spec', None) or {}
    if 'feedback' in spec:
        return spec['feedback']
    if task == 'ihvp-sequence-v4':
        return read_json(ROOT / 'tasks/ihvp-sequence/versions/v4/task.json')['feedback']
    meta = read_json(ROOT / 'tasks' / PUBLIC[task]['family'] / 'meta.json')
    return meta['v63_data']['feedback']


def baseline_path(task: str) -> Path:
    return STORE / 'public-baselines' / f'{task}.json'


# Grading on one slot -------------------------------------------------------------------------------------------
def _abort(store: Store, job: str) -> None:
    """Stop a job past the cap: its grading scope and every container on its slot (leased by this job alone)."""
    subprocess.run(['systemctl', 'stop', f'frontieram-grade-{job}.scope'], capture_output=True, timeout=120)
    spec = store.result_dir(job) / 'spec.json'
    if spec.exists():
        host = read_json(spec)['placement']['docker_host']
        names = subprocess.run(['docker', '--host', host, 'ps', '-aq'], capture_output=True, text=True, timeout=60).stdout.split()
        if names:
            subprocess.run(['docker', '--host', host, 'rm', '-f', *names], capture_output=True, timeout=120)
    for state in ('pending', 'running'):
        path = store.root / 'jobs' / state / f'{job}.json'
        if path.exists():
            data = read_json(path)
            data['aborted'] = 'v6.3 test evaluation reached its cap'
            write_json(store.root / 'jobs/failed' / f'{job}.json', data)
            path.unlink()


def _run(store: Store, runtime: dict, jobs: list[str], cap: float | None) -> list[str]:
    """Grade the queued jobs now; returns the jobs still unfinished at the cap (seconds)."""
    from .cli import context, worker_loop

    layout, broker, _ = context()
    stop = threading.Event()
    threads = {job: threading.Thread(target=worker_loop, args=(layout, broker, runtime, store, Namespace(task=None, drain=True),
                                                               stop, [job]), daemon=True) for job in jobs}
    for thread in threads.values():
        thread.start()
    deadline = None  # the cap counts from the moment grading holds its slot, not from the wait in the queue
    while any(t.is_alive() for t in threads.values()) and (deadline is None or time.monotonic() < deadline):
        if deadline is None and cap is not None and any((store.result_dir(j) / 'spec.json').exists() for j in jobs):
            deadline = time.monotonic() + cap
        time.sleep(2)
    stop.set()
    return [job for job, thread in threads.items() if thread.is_alive()]


def queue(task, store: Store, runtime: dict, submission: str | None, slot: str | None) -> dict:
    """One priority job on one grade slot: a one-shard suite for the suite tasks, a plain job for operator tasks."""
    from .cli import cmd_suite, freeze_reference

    if family(task.name) in SUITE_FAMILIES:
        return cmd_suite(Namespace(store=store.root, task=task.name, shards=1, slots=slot, isolation='shared', hold=False,
                                   cases=None, reference=submission is None, submission=submission, priority=True))
    kind = 'candidate' if submission else 'baseline'
    submission = submission or freeze_reference(store, runtime, task, kind='baseline')
    job = store.enqueue(submission, kind=kind, isolation='shared', note='v6.3 public', extra={'slot': slot, 'priority': True})
    return {'id': job, 'task': task.name, 'submission': submission, 'shards': [{'job': job}]}


# Adapters: grader output -> feedback rows ----------------------------------------------------------------------
def _conic(store: Store, record: dict, partial: dict) -> list[dict]:
    rows, _ = conic_rows(store, record)
    for found in partial.values():
        for case_id, run in found.items():
            rows[case_id] = {'id': case_id, 'group': run.get('group'), 'solved': run.get('outcome') == 'accepted',
                             'status': run.get('status'), 'seconds': run.get('elapsed_seconds'), 'reason': run.get('reason')}
    out = []
    for r in rows.values():
        reason = str(r.get('reason') or r.get('status') or '')
        status = 'passed' if r['solved'] else 'timeout' if 'timeout' in reason or 'time_limit' in reason else \
            'crash' if any(k in reason for k in ('crash', 'nonzero', 'exit', 'oom', 'signal')) else 'wrong'
        out.append({'id': r['id'], 'category': r['group'], 'status': status, 'accuracy': 1.0 if r['solved'] else 0.0,
                    'seconds': r.get('seconds')})
    return out


def _exp2(task, store: Store, record: dict, partial: dict) -> tuple[list[dict], dict]:
    parts, _ = exp2_parts(store, record)
    candidate = parts.setdefault('candidate', {'status': 'ok', 'aggregates': {}, 'reasons': []})
    for found in partial.values():
        candidate['aggregates'].update(found)
    scoring = task.scoring()
    rows = []
    for case in task.cases():
        measured = candidate['aggregates'].get(case['id'])
        if measured is None:
            continue
        verdict = dict(scoring.validate_measurement(measured, scenario=case['scenario']))
        reason = str(verdict.get('reason') or '')
        status = 'passed' if verdict['valid'] else 'timeout' if 'time' in reason and 'limit' in reason else \
            'crash' if any(k in reason for k in ('crash', 'exit', 'protocol', 'memory', 'non_ok', 'reported')) else 'wrong'
        rows.append({'id': case['id'], 'category': case['family'], 'status': status, 'accuracy': None,
                     'seconds': measured.get('time_seconds') if verdict['valid'] else None})
    return rows, candidate


def _galaxy(out: Path) -> list[dict]:
    summary = read_json(out / 'summary.json')
    cases: dict[str, dict] = {}
    for rec in summary.get('records', []):
        # v4 snapshots come in several sizes; its raw error weights each size x family cell equally
        category = f'{rec["family"]} · {rec["n"]}' if rec.get('n') and rec['n'] != 131072 else rec['family']
        row = cases.setdefault(rec['case'], {'id': rec['case'], 'category': category, 'errors': [], 'seconds': 0.0,
                                             'status': 'passed'})
        row['seconds'] = max(row['seconds'], rec.get('cpu_s') or 0.0)
        status = feedback.status_of(rec['status'])
        if status != 'passed' and row['status'] == 'passed':
            row['status'] = status
        if rec.get('error') is not None:
            row['errors'].append(float(rec['error']))
    return [{'id': r['id'], 'category': r['category'], 'status': r['status'],
             'accuracy': sum(r['errors']) / len(r['errors']) if r['status'] == 'passed' and r['errors'] else None,
             'seconds': r['seconds']} for r in cases.values()]


def _polarization(out: Path) -> list[dict]:
    if (out / 'per_scene.csv').exists():  # v3 (grade_vnext.py); held-out feedback scenes are staged as dataset__scene
        import csv
        rows = []
        for r in csv.DictReader((out / 'per_scene.csv').open()):
            status = 'passed' if r['status'] == 'ok' else 'timeout' if 'timeout' in r['status'] else feedback.status_of(r['status'])
            dataset, scene = r['scene'].split('__', 1) if '__' in r['scene'] else (r['dataset'], r['scene'])
            rows.append({'id': f'{dataset}/{scene}', 'category': dataset if '__' in r['scene'] else 'all', 'status': status,
                         'accuracy': float(r['mean_rmse']) if status == 'passed' and r.get('mean_rmse') else None,
                         'seconds': float(r['wall_s']) if r.get('wall_s') else None})
        return rows
    summary = read_json(out / 'summary.json')
    rows = []
    for r in summary.get('scene_rows', []):
        status = 'wrong' if r['status'] == 'submission_failure' and 'timeout' not in str(r.get('reason')) else \
            feedback.status_of(r['status'])
        rows.append({'id': r['scene'], 'category': 'all', 'status': status,
                     'accuracy': r.get('mean_rmse') if status == 'passed' else None, 'seconds': r.get('wall_s')})
    return rows


def _species(out: Path) -> list[dict]:
    summary = read_json(out / 'summary.json')
    return [{'id': r['case'], 'category': 'all', 'status': feedback.status_of(r['status']),
             'accuracy': r.get('normalized_rf', 1.0), 'seconds': r.get('wall_s')} for r in summary.get('records', [])]


def _trajectory(task, out: Path) -> list[dict]:
    receipt = out / 'verifier/receipt.json'
    records = {r['id']: r for r in read_json(receipt).get('cases', [])} if receipt.exists() else {}
    manifest = task.root() / 'results/mcmc-long-run-covariance/formal-v1/private/manifest.json'
    cases = {c['id']: c for c in read_json(manifest)['cases']}
    rows = []
    for case_id, rec in records.items():
        case = cases[case_id]
        status = feedback.status_of(rec.get('status'))
        loss = rec.get('loss') if status == 'passed' and rec.get('loss') is not None else math.sqrt(case['d'])
        rows.append({'id': case_id, 'category': case['model'], 'length': case['length'], 'status': status,
                     'accuracy': loss, 'seconds': rec.get('wall_s')})
    return rows


def _ihvp(out: Path) -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('records', []):
        reason = str(r.get('reason') or '')
        status = ('passed' if r['status'] == 'ok' else 'timeout' if 'wall_limit' in reason else
                  'crash' if r['status'] == 'infrastructure_failure' or reason.startswith(
                      ('memory_limit', 'submission_exception', 'unexpected_worker_exit', 'nonzero_worker_exit')) else 'wrong')
        rows.append({'id': r['case'], 'category': r['family'], 'status': status,
                     'accuracy': r.get('energy_loss') if status == 'passed' else None, 'seconds': r.get('wall_s')})
    return rows


def _cubature(out: Path) -> list[dict]:
    """Per-instance rows of blackbox_cubature.py; the score keeps family, dimension and the log10 relative error."""
    rows = []
    for r in read_json(out / 'summary.json').get('rows', []):
        error = str(r.get('error') or '')
        status = 'passed' if r['ok'] else 'timeout' if 'wall limit' in error else \
            'crash' if 'exited' in error or 'closed stdout' in error else 'wrong'
        floor = r.get('e_floor', -15.0)  # v3 rows carry each instance's reference resolution
        clipped = min(0.0, max(floor, r['log10_rel_error'])) if r['ok'] else None
        rows.append({'id': r['id'], 'category': r['family'], 'dimension': r['dimension'], 'status': status,
                     'log10_rel_error': r.get('log10_rel_error'), 'accuracy': 10 ** clipped if clipped is not None else None,
                     'seconds': r.get('elapsed_sec'),
                     **{k: r[k] for k in ('track', 'cell', 'e_floor') if k in r}})
    return rows


def _continuum(out: Path) -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('per_case', []):
        reason = str(r.get('reason') or '')
        status = 'passed' if r['status'] == 'ok' else 'timeout' if 'timeout' in reason else \
            'crash' if 'nonzero exit' in reason or 'killed' in reason else 'wrong'
        rows.append({'id': r['case_id'], 'category': 'all', 'status': status,
                     'accuracy': r['loss'] if status == 'passed' else None, 'seconds': r.get('elapsed_seconds')})
    return rows


def _fluorescence(out: Path) -> list[dict]:
    if not (out / 'records.json').exists():
        return []
    rows = []
    for r in read_json(out / 'records.json'):
        reason = str(r.get('reason') or '')
        status = 'passed' if r['status'] == 'ok' else 'timeout' if 'timeout' in reason else \
            'crash' if r['status'] == 'infrastructure_failure' or 'exit' in reason or 'oom' in reason else 'wrong'
        rows.append({'id': r['case_id'], 'category': r.get('stratum'), 'status': status,
                     'accuracy': r.get('nmse') if status == 'passed' else None, 'seconds': r.get('wall_s')})
    return rows


def _pdhcg(out: Path) -> list[dict]:
    return [{'id': r['case_id'], 'category': r.get('group'), 'status': 'passed' if r.get('success') else 'wrong',
             'accuracy': None, 'seconds': r.get('penalized_seconds')}
            for r in read_json(out / 'summary.json').get('cases', [])]


def pdhcg_score(rows: list[dict], strong: list[dict]) -> float | None:
    ref = {r['id']: r['seconds'] for r in strong if r.get('seconds')}
    if not rows or any(r['id'] not in ref or not r.get('seconds') for r in rows):
        return None
    g = math.exp(sum(math.log(r['seconds']) for r in rows) / len(rows))
    g_ref = math.exp(sum(math.log(ref[r['id']]) for r in rows) / len(rows))
    return 100 * sum(r['status'] == 'passed' for r in rows) / len(rows) / (1 + g / g_ref)


def _hss(out: Path) -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('rows', []):
        reason = str(r.get('reason') or '')
        status = ('passed' if r.get('ok') else 'timeout' if 'wall limit' in reason else
                  'crash' if 'exited' in reason or 'protocol' in reason else 'wrong')
        rows.append({'id': r['id'], 'category': r['family'], 'regime': r['regime'], 'status': status,
                     'accuracy': float(r.get('log10_excess', 3.0)), 'seconds': r.get('wall_s')})
    return rows


def _mco(out: Path) -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('rows', []):
        reason = str(r.get('reason') or '')
        status = ('passed' if r.get('ok') else 'timeout' if 'timeout' in reason else
                  'crash' if 'child' in reason or 'eof' in reason else 'wrong')
        rows.append({'id': r['id'], 'category': r['family'], 'regime': r['regime'], 'status': status,
                     'accuracy': float(r.get('log10_subopt', 8.0)), 'seconds': r.get('wall_s')})
    return rows


def _wco(out: Path) -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('rows', []):
        reason = str(r.get('reason') or '')
        status = ('passed' if r.get('ok') else 'timeout' if 'timeout' in reason else
                  'crash' if 'eof' in reason or 'unknown_op' in reason else 'wrong')
        rows.append({'id': r['id'], 'category': r['family'], 'regime': r['regime'], 'status': status,
                     'accuracy': float(r.get('error', 3.0)), 'seconds': r.get('wall_s')})
    return rows


def _amg(out: Path) -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('rows', []):
        reason = str(r.get('reason') or '')
        status = ('passed' if r.get('ok') else 'timeout' if 'timeout' in reason else
                  'crash' if 'exit ' in reason else 'wrong')
        rows.append({'id': r['id'], 'category': r['family'], 'regime': r['regime'], 'status': status,
                     'accuracy': float(r.get('log10_kappa', 5.0)), 'seconds': r.get('wall_s')})
    return rows


def _sfm(out: Path, metric: str = 'smoothed_log_error') -> list[dict]:
    rows = []
    for r in read_json(out / 'summary.json').get('rows', []):
        reason = str(r.get('reason') or '')
        status = ('passed' if r.get('ok') else 'timeout' if 'wall limit' in reason else
                  'crash' if 'exited' in reason or 'protocol' in reason else 'wrong')
        rows.append({'id': r['id'], 'category': r['family'], 'regime': r['regime'], 'status': status,
                     'accuracy': float(r.get(metric, 1.0)), 'seconds': r.get('wall_s')})
    return rows


def _rows(task, store: Store, record: dict, partial: dict, which: str = 'candidate') -> list[dict]:
    if family(task.name) == 'conic':
        return _conic(store, record, partial)
    out = store.result_dir(record['shards'][0]['job']) / 'grade' / which
    if not (out / 'summary.json').exists():
        return []
    if task.name == 'sfm-query-complexity-v6':
        return _sfm(out, 'error')
    rows = {'galaxy-gravity': _galaxy, 'polarization-demosaicking': _polarization, 'species-tree': _species,
            'ihvp-sequence': _ihvp, 'blackbox-cubature': _cubature, 'hss-approximation': _hss,
            'memory-convex-opt': _mco, 'galerkin-amg': _amg, 'sfm-query-complexity': _sfm,
            'weakly-convex-oracle': _wco,
            'continuum-estimation': _continuum, 'fluorescence-deconvolution': _fluorescence, 'pdhcg-qp': _pdhcg,
            }.get(family(task.name), lambda o: _trajectory(task, o))(out)
    if task.name == 'continuum-estimation-v2':   # a case's term of R = 12 + mean log10 loss (loss clipped to [1e-12, 1])
        for r in rows:
            if r['accuracy'] is not None:
                r['accuracy'] = 12 + math.log10(min(1.0, max(1e-12, r['accuracy'])))
    if task.name in ('fluorescence-deconvolution-v2', 'fluorescence-deconvolution-v3'):
        for r in rows:
            if r['accuracy'] is not None:
                r['accuracy'] = min(1.0, r['accuracy'])
    return rows


# Raw metrics and the final mapping -----------------------------------------------------------------------------
def raw_error(task: str, rows: list[dict]) -> float | None:
    """The task's own aggregate over the given rows; None if a failure makes the formal submission invalid."""
    if task.startswith(('hss-approximation', 'memory-convex-opt', 'galerkin-amg', 'sfm-query-complexity')):
        if task != 'sfm-query-complexity-v6' and sum(1 for r in rows if r['status'] != 'passed') > len(rows) // 2:
            return None
        by_fr: dict[str, dict[str, list[float]]] = {}
        for r in rows:
            by_fr.setdefault(r['category'], {}).setdefault(r['regime'], []).append(r['accuracy'])
        fam_means = [sum(sum(vs) / len(vs) for vs in regs.values()) / len(regs) for regs in by_fr.values()]
        return sum(fam_means) / len(fam_means) if fam_means else None
    if task.startswith(('galaxy-gravity', 'polarization-demosaicking', 'ihvp-sequence', 'continuum-estimation',
                        'fluorescence-deconvolution')) and any(r['status'] != 'passed' for r in rows):
        return None
    if task.startswith('galaxy-gravity'):
        families: dict[str, list[float]] = {}
        for r in rows:
            families.setdefault(r['category'], []).append(r['accuracy'])
        return sum(sum(v) / len(v) for v in families.values()) / len(families)
    if task == 'trajectory-covariance':
        cells: dict[tuple, list[float]] = {}
        for r in rows:
            cells.setdefault((r['category'], r['length']), []).append(r['accuracy'])
        return sum(sum(v) / len(v) for v in cells.values()) / len(cells)
    return sum(r['accuracy'] for r in rows) / len(rows)


def galaxy_score(raw: float, weak: float, strong: float) -> float:
    """galaxy-gravity v3 log mapping: weak reference 0, strong reference 50, 1e-15 (double precision) 100."""
    if raw >= weak:
        return 0.0
    if raw >= strong:
        return 50 * math.log(weak / raw) / math.log(weak / strong)
    return min(100.0, 50 + 50 * math.log(strong / raw) / math.log(strong / 1e-15))


def cubature_score(task: str, rows: list[dict], weak: list[dict], strong: list[dict]) -> float | None:
    """The final paired-gain mapping (arena/operator_drivers/blackbox_cubature.py) on feedback rows."""
    from .operator_drivers.blackbox_cubature import paired_result

    capped = getattr(TASKS[task], 'FAILURES_CAPPED', False)
    if any(r.get('status') not in feedback.STATUSES for r in rows):
        return None
    if not capped and any(r['status'] != 'passed' for r in rows):
        return 0.0
    if not weak or not strong:
        return None
    if task.startswith('blackbox-cubature-v3'):  # two tracks, cells and per-instance floors
        from .operator_drivers.blackbox_cubature_v3 import gain as gain_v3, score_100 as score_v3

        as_v3 = lambda rs: [{'id': r['id'], 'track': r['track'], 'family': r['category'], 'cell': r['cell'],
                             'e_floor': r['e_floor'], 'log10_rel_error': r['log10_rel_error']} for r in rs]
        candidate, mc = gain_v3(as_v3(rows), as_v3(strong)), gain_v3(as_v3(weak), as_v3(strong))
        if candidate['gain'] < 0 <= mc['gain']:
            return None
        return score_v3(candidate, mc)

    def as_driver(rs):
        return [{'id': r['id'], 'family': r['category'], 'dimension': r['dimension'],
                 'ok': r['status'] == 'passed', 'log10_rel_error': r.get('log10_rel_error')} for r in rs]

    try:
        return paired_result(as_driver(rows), as_driver(weak), as_driver(strong), TASKS[task].guard,
                             failures_capped=capped)['score']
    except (ValueError, KeyError):
        return None


def mapped(task: str, rows: list[dict], weak: list[dict], strong: list[dict]) -> float | None:
    if not rows:
        return None
    if task.startswith('blackbox-cubature'):
        return cubature_score(task, rows, weak, strong)
    if task.startswith('pdhcg-qp'):
        return pdhcg_score(rows, strong)
    if task == 'galerkin-amg-v3' and strong:
        ref_sec = {r['id']: float(r.get('seconds') or 0.0) for r in strong}
        rows = [
            {**r, 'status': 'timeout', 'accuracy': 5.0}
            if r['status'] == 'passed' and float(r.get('seconds') or 0.0) > max(5.0, 1.5 * ref_sec.get(r['id'], 0.0))
            else r
            for r in rows
        ]
        if sum(1 for r in rows if r['status'] != 'passed') > len(rows) / 4:
            return 0.0
    if task == 'hss-approximation-v5' and strong:
        ref_sec = {r['id']: float(r.get('seconds') or 0.0) for r in strong}
        rows = [
            {**r, 'status': 'timeout', 'accuracy': 3.0}
            if r['status'] == 'passed' and float(r.get('seconds') or 0.0) > max(5.0, 1.5 * ref_sec.get(r['id'], 0.0))
            else r
            for r in rows
        ]
        if sum(1 for r in rows if r['status'] != 'passed') > len(rows) / 4:
            return 0.0
    if task == 'sfm-query-complexity-v4' and strong:
        ref_sec = {r['id']: float(r.get('seconds') or 0.0) for r in strong}
        rows = [
            {**r, 'status': 'timeout', 'accuracy': 1.0}
            if r['status'] == 'passed' and float(r.get('seconds') or 0.0) > max(5.0, 1.5 * ref_sec.get(r['id'], 0.0))
            else r
            for r in rows
        ]
        if sum(1 for r in rows if r['status'] != 'passed') > len(rows) / 4:
            return 0.0
    # Frontier-standard versions: same wall-clock conversion as their donors, no failure cliff.
    # A failed case takes the per-case error cap and that is the whole penalty, so it joins the
    # mean instead of zeroing the submission.
    FRONTIER_CAP = {'galerkin-amg-v4': 5.0, 'hss-approximation-v6': 3.0, 'sfm-query-complexity-v5': 1.0,
                    'sfm-query-complexity-v6': 1.0}
    if task in FRONTIER_CAP and strong:
        cap = FRONTIER_CAP[task]
        ref_sec = {r['id']: float(r.get('seconds') or 0.0) for r in strong}
        rows = [
            {**r, 'status': 'timeout', 'accuracy': cap}
            if r['status'] == 'passed' and float(r.get('seconds') or 0.0) > max(5.0, 1.5 * ref_sec.get(r['id'], 0.0))
            else r
            for r in rows
        ]
    raw, low, high = raw_error(task, rows), raw_error(task, weak), raw_error(task, strong)
    if raw is None:
        return 0.0
    if low is None or high is None:
        return None
    return (galaxy_score if task.startswith('galaxy-gravity') else score_100)(raw, low, high)


# Public baselines ------------------------------------------------------------------------------------------------

def conic_v4_baseline(task, store, runtime, slot):
    from .cli import cmd_suite, freeze_reference
    from .conic_v4 import feedback_scorer

    require_public(task)
    expected = {c['id'] for c in task.suite(runtime)}
    base = {'task': task.name, 'created_utc': utc(), 'suites': {}}
    for arm in ('strong', 'weak'):
        cfg = runtime if arm == 'strong' else dict(runtime, conic_reference_root=str(ROOT / 'tasks/conic/references/weak-highs'))
        submission = freeze_reference(store, cfg, task, kind='suite')
        record = cmd_suite(Namespace(store=store.root, task=task.name, shards=1, cases=None, slots=slot,
                                     reference=False, submission=submission, isolation='shared', hold=False))
        _run(store, runtime, [record['shards'][0]['job']], None)
        rows = _conic(store, record, {})
        if {r['id'] for r in rows} != expected or len(rows) != len(expected):
            raise RuntimeError(f'{arm}: conic-v4 feedback calibration incomplete')
        base['suites'][arm] = record['id']
        base[arm] = rows
        base[f'{arm}_raw'] = sum(r['accuracy'] for r in rows) / len(rows)
    if feedback_scorer(dict(rows=base['strong'], weak=base['weak']))(base['strong'], None) != 50:
        raise RuntimeError('conic-v4 feedback anchors not ordered')
    return base


def cmd_public_baseline_v63(args) -> None:
    """Measure the task's references on its public set on one grade slot; the rows anchor every test's feedback."""
    from .runtime import load_runtime

    task, runtime = TASKS[args.task], load_runtime()
    os.environ.update(PUBLIC[task.name]['env'])
    if baseline_path(task.name).exists() and not args.replace:
        raise SystemExit(f'{task.name} already has a v6.3 public baseline; pass --replace to measure another')
    store = Store(PUBLIC[task.name]['store'])
    if task.name == 'conic-v4':
        baseline = conic_v4_baseline(task, store, runtime, args.slot)
    elif family(task.name) in SUITE_FAMILIES:  # measured for v6.2 in the task's public store (arena/public_eval.py)
        old = read_json(store.root / 'public-baselines' / f'{PUBLIC[task.name].get("baseline_task", task.name)}.json')
        baseline = {'task': task.name, 'suite': old['suite'], 'source': 'v6.2 public baseline', 'created_utc': utc()}
    else:
        record = queue(task, store, runtime, None, args.slot)
        unfinished = _run(store, runtime, [record['shards'][0]['job']], None)
        if family(task.name) == 'pdhcg-qp':  # one reference, graded as the candidate part
            rows = {'weak': [], 'strong': _rows(task, store, record, {}, 'candidate')}
        else:
            rows = {which: _rows(task, store, record, {}, which) for which in ('weak', 'strong')}
        if unfinished or not rows['strong'] or (family(task.name) != 'pdhcg-qp' and not rows['weak']):
            raise SystemExit(f'{task.name}: public baseline incomplete (job {record["shards"][0]["job"]})')
        baseline = {'task': task.name, 'job': record['shards'][0]['job'], 'slot': args.slot, 'created_utc': utc(),
                    'provisional': bool(args.provisional), 'weak': rows['weak'], 'strong': rows['strong'],
                    'weak_raw': None if family(task.name) == 'pdhcg-qp' else raw_error(task.name, rows['weak']),
                    'strong_raw': None if family(task.name) == 'pdhcg-qp' else raw_error(task.name, rows['strong'])}
    write_json(baseline_path(task.name), baseline)
    print(json.dumps({k: v for k, v in baseline.items() if k not in ('weak', 'strong')}))


def _reference(task, store: Store) -> dict:
    """Reference rows (and, for the suite tasks, what their scoring needs) from the task's public baseline."""
    baseline = read_json(baseline_path(task.name))
    if task.name == 'conic-v4':
        return {'rows': baseline['strong'], 'weak': baseline['weak']}
    if family(task.name) == 'conic':
        record = read_json(store.root / 'suites' / f'{baseline["suite"]}.json')
        return {'rows': _conic(store, record, {})}
    if family(task.name) == 'exponential':
        record = read_json(store.root / 'suites' / f'{baseline["suite"]}.json')
        panel, _ = exp2_parts(store, record)
        r3 = ROOT / 'tasks/exponential/references/r3/private-measurement.json'
        if task.name == 'exponential-v3' and r3.is_file():
            # Only the public suites enter feedback. The private panel file is the activation marker.
            replacements = read_json(r3.with_name('public-members.json'))
            for name in replacements['drop']:
                panel.pop(name)
            for name, suite in replacements['members'].items():
                parts, missing = exp2_parts(store, read_json(store.root / 'suites' / f'{suite}.json'))
                if missing:
                    raise ValueError(f'Incomplete public reference {name}')
                panel[name] = parts['candidate']
        best, _, _ = task.virtual_best({'parts': panel})
        rows = [{'id': c['id'], 'category': c['family'], 'status': 'passed', 'accuracy': None,
                 'seconds': best[c['id']]['time_seconds']} for c in task.cases() if c['id'] in best]
        return {'rows': rows, 'best': best}
    return {'rows': baseline['strong'], 'weak': baseline['weak']}


# One test --------------------------------------------------------------------------------------------------------
def evaluate(task, store: Store, runtime: dict, source: Path, slot: str, cap: float | None, label: str) -> dict:
    cfg = config(task.name)
    submission, directory = store.new_submission(task.name, {'origin': 'v6.3 test', 'label': label})
    tar_directory(source.resolve(), directory / 'incoming.tar')
    stage = directory / 'stage'
    try:
        task.stage(runtime, directory / 'incoming.tar', stage)
    except Exception as error:  # the formal staging rejects it: the verdict a formal submission would get
        return feedback.invalid(task.name, str(error))
    shutil.move(stage / 'source.tar', directory / 'source.tar')
    shutil.move(stage / 'source_manifest.json', directory / 'source_manifest.json')
    shutil.rmtree(stage)
    (directory / 'incoming.tar').unlink()
    store.update_submission(submission, status='frozen')
    record = queue(task, store, runtime, submission, slot)
    job = record['shards'][0]['job']
    unfinished = _run(store, runtime, [job], cap)
    partial = {}
    if unfinished:
        if family(task.name) == 'conic':
            partial[job] = _harvest_conic(store, job)
        elif family(task.name) == 'exponential':
            report = store.result_dir(job) / 'grade/evaluation.json'
            partial[job] = read_json(report).get('aggregates', {}) if report.exists() else {}
        _abort(store, job)
    return report_from(task, store, record, partial, unfinished)


def public_scope(task, store: Store, job: str) -> bool:
    """Did this job grade the public-feedback data? (Case IDs of some tasks overlap between public and held-out sets.)"""
    grade = store.result_dir(job) / 'grade'
    fam = family(task.name)
    if fam == 'species-tree':
        return read_json(grade / 'candidate/summary.json').get('scope') == 'public-dev' if (grade / 'candidate/summary.json').exists() else True
    if fam == 'polarization-demosaicking':
        if not (grade / 'candidate/summary.json').exists():
            return True
        summary = read_json(grade / 'candidate/summary.json')
        return summary.get('scope') == 'public-feedback' or summary.get('mode') == 'dev'
    if fam == 'pdhcg-qp':
        return read_json(grade / 'metrics.json').get('split') == 'public' if (grade / 'metrics.json').exists() else True
    if fam == 'fluorescence-deconvolution':
        summary = grade / 'candidate/summary.json'
        return read_json(summary).get('scope') == 'public' if summary.exists() else True
    if fam == 'continuum-estimation':  # feedback: the 15 held-out cases (since 2026-11-26); public: the 8 examples
        summary = grade / 'candidate/summary.json'
        return read_json(summary).get('partition') in ('feedback', 'public') if summary.exists() else True
    # SFM v6 shares its family's split marker with earlier versions.
    if fam in ('blackbox-cubature', 'hss-approximation', 'memory-convex-opt', 'galerkin-amg',
               'sfm-query-complexity', 'weakly-convex-oracle'):
        part = read_json(grade / 'metrics.json')['parts'].get('candidate', {}) if (grade / 'metrics.json').exists() else {}
        return part.get('data', 'public') == 'public'
    if fam == 'galaxy-gravity':
        config = grade / 'candidate-config.json'
        return all('/public-dev/' in c['input'] for c in read_json(config)['cases']) if config.exists() else True
    return True


def public_cases(task) -> set[str]:
    """The case IDs of this version's public-feedback set."""
    if family(task.name) == 'conic':
        from .runtime import load_runtime
        return {c['id'] for c in task.suite(load_runtime())}
    if family(task.name) == 'exponential':
        return {c['id'] for c in task.cases()}
    return {r['id'] for r in _reference(task, Store(PUBLIC[task.name]['store']))['rows']}


def report_from(task, store: Store, record: dict, partial: dict, unfinished: list | None = None) -> dict:
    """The feedback report for one graded public job (also usable on an earlier graded suite, for checks)."""
    cfg = config(task.name)
    job = record['shards'][0]['job']
    reference = _reference(task, store)
    if family(task.name) == 'exponential':
        rows, candidate = _exp2(task, store, record, partial)
    else:
        rows, candidate = _rows(task, store, record, partial), None
    if not rows:
        result = store.result_dir(job) / 'grade' / 'candidate' / 'summary.json'
        reason = read_json(result).get('reason') if result.exists() else None
        if result.exists() and read_json(result).get('status') == 'submission_failure':
            return feedback.invalid(task.name, str(reason or 'the submission failed before any case ran'))
        # conic records its verdict in metrics.json instead (a failed build.sh: outcome submission_error)
        metrics = store.result_dir(job) / 'grade' / 'metrics.json'
        summary = read_json(metrics).get('summary') if metrics.exists() else None
        if isinstance(summary, dict) and summary.get('outcome') == 'submission_error':
            return feedback.invalid(task.name, str(summary.get('reason') or 'the submission failed before any case ran'))
        return feedback.unmeasured(task.name, 'no case finished within the cap' if unfinished else str(reason or 'grading failed'))
    universe = public_cases(task)
    if not public_scope(task, store, job) or (family(task.name) not in SUITE_FAMILIES and any(r['id'] not in universe for r in rows)):
        return feedback.unmeasured(task.name, 'evaluator-side check failed')  # never report on any other data
    rows = [r for r in rows if r['id'] in universe]
    ids = {r['id'] for r in rows}
    ref_rows = [r for r in reference['rows'] if r['id'] in ids]
    total_cases = len(universe)

    if task.name == 'conic-v4':
        from .conic_v4 import feedback_scorer
        score_of = feedback_scorer(reference)
    elif family(task.name) == 'conic':
        def score_of(mine, theirs):
            return conic_score(sum(r['accuracy'] for r in mine) / len(mine), sum(r['accuracy'] for r in theirs) / len(theirs)) \
                if mine and theirs else None
    elif family(task.name) == 'exponential':
        def score_of(mine, theirs):  # plain mean of the per-case scores; a failed case scores 0
            best = {r['id']: r['seconds'] for r in theirs}
            scores = [100 / (1 + r['seconds'] / best[r['id']]) if r['status'] == 'passed' else 0.0
                      for r in mine if best.get(r['id'])]
            return sum(scores) / len(scores) if scores else None
    else:
        weak = {r['id']: r for r in reference['weak']}

        def score_of(mine, theirs):
            return mapped(task.name, mine, [weak[r['id']] for r in mine if r['id'] in weak], theirs)

    total = score_of(rows, ref_rows)
    if task.name in ('blackbox-cubature-v2', 'blackbox-cubature-v4', 'blackbox-cubature-v5', 'blackbox-cubature-v6',
                     'conic-v4') and total is None:
        return feedback.unmeasured(task.name, 'incomplete paired measurements or invalid public anchors')
    if family(task.name) == 'exponential':
        from .exponential_v2 import per_case_score
        cases = [c for c in task.cases() if c['id'] in ids]
        if any(c['role'] == 'scored' for c in cases):  # the formal per-case hierarchical mean, as in the final score
            measured = {k: v for k, v in candidate['aggregates'].items() if k in ids}
            scored = task.scoring().score_submission(cases, measured, {c['id']: reference['best'][c['id']] for c in cases})
            total = per_case_score(cases, scored['case_results']) if scored['controls_valid'] else 0.0
    report = feedback.build(task.name, rows, ref_rows, score=total, categorized=bool(cfg.get('category')),
                            accuracy_name=cfg.get('accuracy'), lower_is_better=cfg.get('lower_is_better', True),
                            timed=cfg.get('timed', True), category_score=score_of,
                            not_evaluated=max(0, total_cases - len(rows)), note=cfg.get('note', ''))
    if cfg.get('ci') and total is not None:
        ci = feedback.intervals(rows, ref_rows, score_of, seed=int(hashlib.sha256(job.encode()).hexdigest()[:8], 16))
        report['score_ci'] = ci['total']
        for name, part in report['categories'].items():
            part['score_ci'] = ci['categories'].get(name)
    return report


def require_public(task) -> None:
    """Refuse to grade unless the public-feedback data is the data this process will grade (never held-out data)."""
    from . import runtime as runtime_module

    env = PUBLIC[task.name]['env']
    if 'FRONTIERAM_RUNTIME' in env and runtime_module.RUNTIME != Path(env['FRONTIERAM_RUNTIME']).resolve():
        raise SystemExit(f'{task.name}: the evaluator runtime is {runtime_module.RUNTIME}, not the public-feedback runtime')
    for name in ('FRONTIERAM_EXP2_SEAL', 'FRONTIERAM_EXP3_SEAL'):
        if name in env and task.seal != Path(env[name]):
            raise SystemExit(f'{task.name}: the sealed data is {task.seal}, not the public-feedback seal')


def cmd_public_eval_v63(args) -> None:
    from .runtime import load_runtime

    task, runtime = TASKS[args.task], load_runtime()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(PUBLIC[task.name]['env'])
    require_public(task)
    report = evaluate(task, Store(PUBLIC[task.name]['store']), runtime, Path(args.source), args.slot, args.cap,
                      args.label or 'v6.3 test')
    report['created_utc'] = utc()
    write_json(out / 'report.json', report)
    (out / 'report.md').write_text(feedback.render(report))
    print(json.dumps({k: report.get(k) for k in ('task', 'status', 'score')}), flush=True)
    os._exit(0)  # daemon grading threads of an aborted job must not keep the process alive
