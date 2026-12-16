"""Test-time scaling curves of the v6.3 iterative setting: the private score of each test snapshot an agent submitted.

During an iterative attempt the agent only sees public feedback; every `submit --test` froze its source
(dev-runs/<run>/evaluations/test-NN/source.tar). After the attempt has ended, this grades those frozen snapshots on the
private set with the formal grader, in a separate store (var/stores/store-curves, with copies of the formal store's
active baselines, so anchors and pairing are the formal ones). Nothing is reported back to any agent and no formal
score changes. The curve of a cell is the private score of its latest test snapshot at each time (user decision
2026-11-26), ending at the formal score.

  inventory          snapshots of the board's iterative cells -> var/raw/scale-curves/inventory.json
  register TASK...   stage every snapshot into the curves store as a submission (re-validated like any archive)
  grade TASK...      grade the registered snapshots on private (slot broker; polarization only with development idle);
                     --queue-only queues them for `spare`
  rerun LOG...       stage and grade finished iterative reruns before switching the published board and its curves
  spare TASK...      grade the queued jobs of TASK... only from memory the formal reruns leave over
  release            put a task's held shards back in the queue once none of its shards is pending or running
  collect            private score and raw metric per snapshot -> var/raw/scale-curves/scores.json
  regrade SUB...     grade snapshots again after abnormal load; the new job replaces the old one
  curves             per-cell step curves, the per-model average over the fully graded tasks, summary rows, grading
                     progress and SVG panels -> var/raw/scale-curves/{curves.json,svg/}
  export             the curves for the README and dashboard pages -> dashboard/assets/scale/, dashboard/scale.json

Usage: FRONTIERAM_RUNTIME=$PWD/.runtime-recal scale-curves.py inventory|register|grade|collect|curves [TASK ...] [--workers N]
"""

import argparse
import fcntl
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.site.board_stats import COLORS, DASHED, HIDDEN, current_model_order

FORMAL = ROOT / 'var/stores/store-v63'
CURVES = ROOT / 'var/stores/store-curves'
OUT = ROOT / 'var/raw/scale-curves'
TAGS = {'gpt-6.2-sol': 'sol62', 'gpt-6-astra': 'astra', 'gpt-6.1-sol': 'sol', 'claude-opus-5-5': 'opus', 'hy4': 'hy4',
        'qwen4-max': 'qwen4', 'qwen3.8-max-0902': 'qwen', 'minimax-m4': 'minimax4', 'glm-5.4': 'glm', 'glm-5.3': 'glm53',
        'minimax-m3.1-flash': 'minimax', 'kimi-k3.1-pro': 'k31pro', 'deepseek-flash': 'dsflash',
        'intern-s2': 'intern'}
# task -> (family, v6.3 result-group version)
TASKS = {'continuum-estimation-v2': ('continuum-estimation', 'v2'),
         'fluorescence-deconvolution-v2': ('fluorescence-deconvolution', 'v2'),
         'blackbox-cubature-v4': ('blackbox-cubature', 'v4'), 'ihvp-sequence-v4': ('ihvp-sequence', 'v4'),
         'polarization-demosaicking-v3': ('polarization-demosaicking', 'v3'), 'conic': ('conic', 'v3'),
         'trajectory-covariance-v2': ('trajectory-covariance', 'v2'), 'species-tree-v3': ('species-tree', 'v3'),
         'exponential-v3': ('exponential', 'v3'), 'galaxy-gravity-v4': ('galaxy-gravity', 'v4')}
NEW_TASKS = {'conic-v4', 'blackbox-cubature-v6', 'fluorescence-deconvolution-v3'}
for _task in NEW_TASKS:
    _family, _version = _task.rsplit('-', 1)
    _groups = json.loads((ROOT / 'tasks' / _family / 'meta.json').read_text())['result_groups']
    if _groups[0]['version'] == _version:
        TASKS = {(_task if family == _family else key): (family, _version if family == _family else version)
                 for key, (family, version) in TASKS.items()}
SUITE_TASKS = {'conic', 'conic-v4', 'trajectory-covariance-v2', 'species-tree-v3', 'exponential-v3',
               'galaxy-gravity-v4', 'exponential-v3.1', 'exponential-dual-v2'}
# scored against a reference suite, which their scorers read from the candidate's store (scripts/rounds/v63-grade.sh)
REFERENCE_TASKS = {'trajectory-covariance-v2', 'species-tree-v3', 'galaxy-gravity-v4'}
EXP_PANEL = ('var/stores/store', 'suite-exponential-v2-20261109T032227Z-c09381')   # as scripts/rounds/v63-grade.sh
# Linear-anchor tasks: every snapshot is scored from its raw error on the formal store's active anchors, so a reference
# that changes after the snapshot was graded is followed, as the formal rescoring did (scripts/rounds/*-rescore.py).
LINEAR_TASKS = {'continuum-estimation-v2', 'fluorescence-deconvolution-v2', 'fluorescence-deconvolution-v3',
                'polarization-demosaicking-v3'}
RESCORED_TASKS = {'polarization-demosaicking-v3', 'continuum-estimation-v2', 'trajectory-covariance-v2'}
# Costly tasks (results/OPEN_ITEMS.md, 11-27 plan): only the latest snapshot at each checkpoint is graded, so their curves
# are exact at the checkpoints; conic on a fixed stratified third of its instances, scored against the reference's and
# the weak anchor's rates on the same instances.
CHECKPOINTS = (15, 30, 60, 90, 120, 180, 240, 300, 360)
CHECKPOINT_TASKS = {'conic', 'conic-v4', 'trajectory-covariance-v2', 'species-tree-v3', 'exponential-v3', 'galaxy-gravity-v4',
                    'exponential-v3.1', 'exponential-dual-v2'}
# Dual (experiment plus theory) tasks: the experiment (program) part only (user, 2026-12-02). A cell's snapshots are
# graded as the program task of its submission (exponential-v3.1 and exponential-dual-v2 keep v3's program grading;
# hss-approximation-v1) and its curve ends at the cell's program score. Outside the averages; attempts run up to 6 hours.
DUAL = ('exponential-dual', 'hss-approximation')
DUAL_MINUTES = 360
DUAL_MARKS = (60, 120, 180, 240, 300, 360)
EXP_TASKS = {'exponential-v3', 'exponential-v3.1', 'exponential-dual-v2'}   # suites scored per case on the panel
CONIC_RUNTIME = ROOT / '.runtime-conic-v3'
CONIC_RUNTIMES = {'conic': CONIC_RUNTIME, 'conic-v4': ROOT / '.runtime-conic-v4'}
CONIC_MANIFEST = CONIC_RUNTIME / 'tasks/conic/original/tests/private/data/manifest.json'
CONIC_WEAK = FORMAL / 'suites/suite-conic-20261126T100025Z-507120.report.json'   # HiGHS weak anchor, 165 of 650
DIRECT_TASKS = {'ihvp-sequence-v4'}            # graded by the operator driver on private, outside the job queue
DEV_IDLE_TASKS = {'polarization-demosaicking-v3'}


def board_cells(task: str) -> list[dict]:
    family, version = TASKS[task]
    meta = json.loads((ROOT / 'tasks' / family / 'meta.json').read_text())
    group = next(g for g in meta['result_groups'] if g.get('protocol') == 'v6.3' and g.get('version') == version)
    # an unmeasured cell (score None: an earlier attempt shown until its replacement has a result) has no curve
    return [r for r in group['results'] if r['setting'] == '迭代' and r['model'] in TAGS and r.get('score') is not None]


def snapshot_rows(task: str, grade_task: str, cell: dict, run: str, formal) -> list[dict]:
    """The test snapshots of one cell's attempt and its end; `task` names the curve, `grade_task` the arena task its
    snapshots are graded as."""
    n = cell.get('attempt', 1)
    result = json.loads((FORMAL / 'dev-runs' / run / 'develop_result.json').read_text())
    tests = [e for e in result.get('evaluations') or [] if e.get('kind') == 'test']
    latest = {max((e['n'] for e in tests if (e.get('requested_at_seconds') or 0) <= 60 * m), default=None)
              for m in CHECKPOINTS} - {None}
    rows = []
    for e in tests:
        tar = FORMAL / 'dev-runs' / run / 'evaluations' / f'test-{e["n"]:02d}' / 'source.tar'
        rows.append({'task': task, 'grade_task': grade_task, 'model': cell['model'], 'attempt': n, 'run': run,
                     'test': e['n'], 't_s': e.get('requested_at_seconds'), 'public_score': e.get('score'),
                     'public_status': e.get('status'), 'archive': str(tar.relative_to(ROOT)),
                     'archive_present': tar.is_file(), 'checkpoint': e['n'] in latest})
    rows.append({'task': task, 'grade_task': grade_task, 'model': cell['model'], 'attempt': n, 'run': run, 'test': None,
                 't_s': result.get('development_seconds'), 'final': True, 'submission': cell.get('submission'),
                 'formal_score': formal, 'stop': result.get('agent_stop_reason')})
    return rows


def dual_cells(family: str) -> list[dict]:
    """The iterative cells of the dual task's newest v6.3 group that have a program score."""
    meta = json.loads((ROOT / 'tasks' / family / 'meta.json').read_text())
    group = next((g for g in meta['result_groups'] if g.get('protocol') == 'v6.3'), {})
    return [r for r in group.get('results', []) if r.get('setting') == '迭代' and r.get('program_score') is not None]


def dual_version(family: str) -> str:
    meta = json.loads((ROOT / 'tasks' / family / 'meta.json').read_text())
    return next((g.get('version', '') for g in meta['result_groups'] if g.get('protocol') == 'v6.3'), '')


def grade_task(row: dict) -> str:
    return row.get('grade_task', row['task'])


def inventory() -> list[dict]:
    rows = []
    for task in TASKS:
        for cell in board_cells(task):
            n = cell.get('attempt', 1)
            log = ROOT / f'var/stores/store/reruns/v63-{TAGS[cell["model"]]}-iterative-{task}-{n}.log'
            finished = [json.loads(line) for line in log.read_text().splitlines() if 'develop_finished' in line]
            rows += snapshot_rows(task, task, cell, finished[-1]['run'], cell.get('score'))
    for family in DUAL:
        for cell in dual_cells(family):
            submission = json.loads((FORMAL / 'submissions' / cell['submission'] / 'meta.json').read_text())
            rows += snapshot_rows(family, submission['task'], cell, submission['dev_run'], float(cell['program_score']))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'inventory.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(json.dumps({'cells': sum(1 for r in rows if r.get('final')), 'snapshots': sum(1 for r in rows if not r.get('final'))}))
    return rows


def key(row: dict) -> str:
    return f'{row["run"]}/test-{row["test"]:02d}'


def load(name: str) -> dict:
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else {}


def save(name: str, data: dict) -> None:
    tmp = OUT / (name + '.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.replace(OUT / name)


def record_queued(entries: dict) -> None:
    """Merge into queued.json under a lock, since one grading process per task may run at the same time."""
    with open(OUT / 'queued.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save('queued.json', {**load('queued.json'), **entries})


def anchor_suite(task: str) -> str:
    """The reference suite the formal grading scores TASK against: its latest anchor event in the v6.3 grading log."""
    log = (ROOT / 'var/stores/store/reruns/v63-grade.log').read_text().splitlines()
    return [json.loads(line) for line in log if f'"event": "anchor", "label": "{task}"' in line][-1]['suite']


def active_anchors(task: str) -> tuple[float, float]:
    """(weak, strong) raw errors of the formal store's active baseline."""
    active = (FORMAL / 'baselines' / task / 'ACTIVE').read_text().strip()
    parts = json.loads((FORMAL / 'baselines' / task / active / 'baseline.json').read_text())['metrics']['parts']
    return parts['weak']['raw_error'], parts['strong']['raw_error']


def prepare_store(task: str) -> None:
    """The curves store grades with the formal store's active baseline (anchors, paired reference)."""
    from arena.store import Store
    Store(CURVES)
    if task in DIRECT_TASKS or task in CONIC_RUNTIMES or task in EXP_TASKS:
        return
    if task in REFERENCE_TASKS:
        record = FORMAL / 'suites' / f'{anchor_suite(task)}.json'
        if not (CURVES / 'suites' / record.name).exists():
            (CURVES / 'suites').mkdir(parents=True, exist_ok=True)
            shutil.copy2(record, CURVES / 'suites' / record.name)
            for shard in json.loads(record.read_text())['shards']:
                metrics = CURVES / 'results' / shard['job'] / 'grade/metrics.json'
                metrics.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(FORMAL / 'results' / shard['job'] / 'grade/metrics.json', metrics)
        return
    active = (FORMAL / 'baselines' / task / 'ACTIVE').read_text().strip()
    # a baseline derived from another measurement (polarization's 116 scored scenes) has no reference submission
    for src, dst in ((FORMAL / 'baselines' / task, CURVES / 'baselines' / task),
                     (FORMAL / 'submissions' / active, CURVES / 'submissions' / active)):
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst, symlinks=True)


def register(tasks: list[str], rows: list[dict] | None = None) -> None:
    from arena.runtime import load_runtime, sha
    from arena.store import Store
    from arena.tasks import TASKS as ARENA_TASKS
    runtime, store, registry = load_runtime(), Store(CURVES), load('registry.json')
    for name in set(tasks) & CONIC_RUNTIMES.keys():
        if runtime['profile_path'] != str(CONIC_RUNTIMES[name] / 'conic-profile.json'):
            raise SystemExit(f'register {name} with FRONTIERAM_RUNTIME={CONIC_RUNTIMES[name]}')
    if rows is None:
        rows = load('inventory.json')
    for row in rows:
        if row.get('final') or grade_task(row) not in tasks or key(row) in registry or not row['archive_present']:
            continue
        if grade_task(row) in CHECKPOINT_TASKS and not row.get('checkpoint'):
            continue
        task = ARENA_TASKS[grade_task(row)]
        prepare_store(grade_task(row))
        origin = {'origin': 'scale-snapshot', **{k: row[k] for k in ('model', 'run', 'test', 't_s', 'public_score')},
                  'protocol': 'v6.3', 'setting': 'iterative'}
        submission_id, directory = store.new_submission(task.name, origin)
        stage = directory / 'stage'
        try:
            task.stage(runtime, ROOT / row['archive'], stage)
            shutil.move(stage / 'source.tar', directory / 'source.tar')
            shutil.move(stage / 'source_manifest.json', directory / 'source_manifest.json')
            store.update_submission(submission_id, status='frozen', source_sha256=sha(directory / 'source.tar'))
            registry[key(row)] = submission_id
        except Exception as error:     # a snapshot the formal freeze would reject counts as an invalid candidate
            store.update_submission(submission_id, status='invalid_submission', reason=str(error)[:300])
            registry[key(row)] = submission_id
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        save('registry.json', registry)
    print(json.dumps({'registered': len(registry)}))


def bench(*args: str, runtime: Path | None = None) -> list[dict]:
    env = {**os.environ, 'FRONTIERAM_RUNTIME': str(runtime)} if runtime else None
    done = subprocess.run([str(ROOT / 'bench'), '--store', str(CURVES), *args], cwd=ROOT, capture_output=True, text=True,
                          env=env)
    rows = []
    for line in done.stdout.splitlines():
        if line.startswith('{'):
            try:
                rows.append(json.loads(line))
            except ValueError:   # suite-report prints its report indented over several lines
                continue
    return rows


def conic_subset(task='conic') -> Path:
    """A fixed third of the 650 conic instances, every third by hash within each cone family x reference-solved stratum
    (the reference left unsolved exactly the instances whose limit is the 18 s unsolved limit)."""
    path = OUT / f'{task}-subset.json'
    if not path.exists():
        strata: dict[tuple, list[str]] = {}
        if task == 'conic-v4':
            from scripts.grade.conic_v4 import load_anchors
            anchors = load_anchors()
            profile = json.loads((CONIC_RUNTIMES[task] / 'conic-profile.json').read_text())
            manifest = Path(profile['task_root']) / 'tests/private/data/manifest.json'
        else:
            manifest = CONIC_MANIFEST
        for row in json.loads(manifest.read_text())['instances']:
            solved = anchors['strong'][row['id']] if task == 'conic-v4' else row['time_limit_seconds'] != 18.
            strata.setdefault((row['group'], solved), []).append(row['id'])
        chosen = [i for ids in strata.values() for i in sorted(ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[::3]]
        path.write_text(json.dumps(sorted(chosen)) + '\n')
    return path


def conic_score(report: dict) -> dict:
    """Weak-anchor mapping (scripts/rounds/v63-grade.sh) with p, p0 and p_B all on the subset's instances."""
    version = report.get('task', 'conic')
    subset = set(json.loads(conic_subset(version).read_text()))
    if version == 'conic-v4':
        from scripts.grade.conic_v4 import load_anchors, rate_record
        if not report.get('complete') or {r['case_id'] for r in report['cases']} != subset:
            return {'score': None, 'status': 'incomplete'}
        return rate_record(report['cases'], load_anchors())
    solved_by_reference = {r['id'] for r in json.loads(CONIC_MANIFEST.read_text())['instances'] if r['time_limit_seconds'] != 18.0}
    weak = {c['case_id'] for c in json.loads(CONIC_WEAK.read_text())['cases'] if c['success']}
    cases = [c for c in report['cases'] if c['case_id'] in subset]
    if len(cases) != len(subset) or not report.get('complete'):
        return {'score': None, 'status': 'incomplete'}
    p = sum(c['success'] for c in cases) / len(subset)
    p0, pb = len(weak & subset) / len(subset), len(solved_by_reference & subset) / len(subset)
    score = 0.0 if p <= p0 else 50 * (p - p0) / (pb - p0) if p <= pb else 50 + 50 * (p - pb) / (1 - pb)
    return {'score': score, 'status': 'ok', 'raw_error': p, 'p0': p0, 'p_B': pb, 'cases': len(subset)}


def grade(tasks: list[str], workers: int, queue_only: bool = False, rows: list[dict] | None = None) -> None:
    from arena.store import Store
    store, registry, queued = Store(CURVES), load('registry.json'), load('queued.json')
    if rows is None:
        rows = load('inventory.json')
    for task in tasks:
        pending = [registry[key(r)] for r in rows if not r.get('final') and grade_task(r) == task
                   and key(r) in registry and registry[key(r)] not in queued]
        pending = [s for s in pending if store.submission(s).get('status') == 'frozen']
        if task in DIRECT_TASKS:
            grade_direct(task, pending, workers)
            continue
        for submission in pending:
            if task in SUITE_TASKS:
                subset = ['--cases', str(conic_subset(task))] if task in CONIC_RUNTIMES else []
                record = bench('suite', '--task', task, '--submission', submission, '--shards', '7', '--isolation', 'shared',
                               '--cap-s', '3600', *subset, runtime=CONIC_RUNTIMES.get(task))
                queued[submission] = {'suite': record[-1]['id']}
            else:
                isolation = 'dev_idle' if task in DEV_IDLE_TASKS else 'shared'
                queued[submission] = {'job': store.enqueue(submission, kind='candidate', isolation=isolation,
                                                           note='scale-curves')}
            record_queued({submission: queued[submission]})
        if pending and not queue_only:
            env = {**os.environ, 'FRONTIERAM_RUNTIME': str(CONIC_RUNTIMES[task])} if task in CONIC_RUNTIMES else None
            subprocess.run([str(ROOT / 'bench'), '--store', str(CURVES), 'grade-worker', '--task', task, '--workers',
                            str(workers), '--drain'], cwd=ROOT, check=False, env=env)


def rerun_rows(logs: list[str]) -> list[dict]:
    """Only completed attempts. The official inventory stays untouched until the new scores are ready."""
    rows = []
    for log in map(Path, logs):
        events = [json.loads(line) for line in log.read_text().splitlines() if 'develop_finished' in line]
        if not events or events[-1]['status'] not in ('frozen', 'invalid_submission'):
            raise ValueError(f'{log.name}: development not finished or unmeasured')
        end = events[-1]
        meta = json.loads((FORMAL / 'submissions' / end['submission'] / 'meta.json').read_text())
        task = meta['task']
        if task not in TASKS.keys() | NEW_TASKS or meta['setting'] != 'iterative' or meta['protocol'] != 'v6.3' or meta['smoke']:
            raise ValueError(f'{log.name}: not a formal v6.3 iteration')
        cell = dict(model=meta['model'], attempt=int(log.stem.rsplit('-', 1)[1]), submission=end['submission'])
        rows.extend(r for r in snapshot_rows(task, task, cell, meta['dev_run'], None) if not r.get('final'))
    return rows


# Formal attempt lanes the spare leaves room for, by their queue file, with their concurrency: the conic rerun lane
# (scripts/rounds/conic-feedback-reruns.sh) and the GLM-5.4 lane on the apihy channel (scripts/rounds/glm54-apihy.sh)
RERUN_LANES = {'conic-feedback-queue.txt': 3, 'glm54-apihy-queue.txt': 5}
TEST_GIB, DEV_GIB = 8.5, 8.5               # test lease of an iterative attempt, largest development lease


def spare(tasks: list[str], most: int) -> None:
    """Grade the queued pilot jobs of TASK... only from memory the formal runs leave over: nothing starts while a v6.3
    test waits, and while the rerun lane runs, each running attempt keeps room for a test and each attempt not yet
    started keeps room for its development lease. One process per runtime (conic has its own); they share a gate lock."""
    import threading
    import time

    import arena.tasks  # noqa: F401
    from arena.cli import context, grade_job
    from arena.store import Store
    from arena.tasks import TASKS as ARENA_TASKS

    layout, broker, runtime = context()
    store, gib = Store(CURVES), 2 ** 30
    store.recover()
    threads: list[threading.Thread] = []

    def run(job: dict) -> None:
        try:
            grade_job(layout, broker, runtime, store, job)
        except Exception as error:
            store.finish(job, 'failed', status='unmeasured', reason=f'{type(error).__name__}: {error}')

    while True:
        threads = [t for t in threads if t.is_alive()]
        # the tasks in the order given: their queues drain one after another
        pending = sorted((j for j in store.jobs('pending') if j['task'] in tasks), key=lambda j: (tasks.index(j['task']), j['id']))
        if not pending and not threads:
            return
        if pending and len(threads) < most:
            with open(OUT / 'spare.lock', 'w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                attempts = sum(n for queue, n in RERUN_LANES.items()
                               if subprocess.run(['pgrep', '-f', queue], capture_output=True).returncode == 0)
                live = broker._live('attempt')
                # room for one test at a time (iterative tests are short and rarely overlap; reserving one per running
                # attempt stopped all spare grading while five GLM-5.4 attempts ran, 12-02) and for the lane's
                # attempts that have not started yet
                reserve = (min(live, 1) * TEST_GIB + max(0, attempts - live) * DEV_GIB) * gib if attempts else 0
                used = sum(int(r.get('memory_bytes', 0)) for r in broker.leases())
                need = ARENA_TASKS[pending[0]['task']].grade_memory
                if broker._live('priority') == 0 and used + need + reserve <= layout['memory_budget_bytes']:
                    job = store.claim(job_id=pending[0]['id'])
                    if job is not None:
                        thread = threading.Thread(target=run, args=(job,), daemon=True)
                        thread.start()
                        threads.append(thread)
                        print(json.dumps({'event': 'spare_start', 'job': job['id'], 'task': job['task'], 'time': time.strftime('%H:%M:%S'),
                                          'free_gib': round((layout['memory_budget_bytes'] - used - need) / gib, 1),
                                          'reserve_gib': round(reserve / gib, 1)}), flush=True)
                        owner = f'grade {job["id"]}'
                        for _ in range(60):   # hold the gate until its lease counts
                            if not thread.is_alive() or any(r.get('owner') == owner for r in broker.leases()):
                                break
                            time.sleep(1)
                        continue
        time.sleep(15)


def grade_direct(task: str, submissions: list[str], workers: int) -> None:
    """ihvp-sequence-v4: the operator driver on the private split, as scripts/analyze/ihvp-v4-runs.py final."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    import arena.tasks  # noqa: F401
    from arena.cli import context, placement_for
    from arena.slots import Broker
    from arena.tasks import TASKS as ARENA_TASKS

    layout, _, _ = context()
    broker, arena_task = Broker(layout), ARENA_TASKS[task]

    def one(submission):
        out = CURVES / 'ihvp-v4' / f'{submission}-private'
        if (out / 'summary.json').exists():
            return
        source = CURVES / 'ihvp-v4' / 'sources' / submission
        if not source.exists():
            source.mkdir(parents=True)
            with tarfile.open(CURVES / 'submissions' / submission / 'source.tar') as tar:
                tar.extractall(source, filter='data')
        shutil.rmtree(out, ignore_errors=True)
        with broker.acquire('grade', arena_task.grade_memory, f'scale curves {submission}', isolation='shared') as lease:
            arena_task.run_grader(source, out, placement_for(lease, layout), split='private')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, submissions))
    record_queued({submission: {'direct': f'ihvp-v4/{submission}-private'} for submission in submissions})


def release() -> None:
    """Put a task's held shards (the intermediate checkpoints set aside so the first and last snapshots of each cell were
    graded first) back in the queue once none of its shards is pending or running."""
    from arena.store import Store
    store, held = Store(CURVES), CURVES / 'jobs/held'
    busy = {j['task'] for state in ('pending', 'running') for j in store.jobs(state)}
    moved = {}
    for job in store.jobs('held'):
        if job['task'] not in busy:
            os.rename(held / f'{job["id"]}.json', CURVES / 'jobs/pending' / f'{job["id"]}.json')
            moved[job['task']] = moved.get(job['task'], 0) + 1
    print(json.dumps({'released': moved}))


def regrade(submissions: list[str]) -> None:
    """Grade snapshots once more (their first grading met abnormal machine load, results/OPEN_ITEMS.md 11-26); the new job
    replaces the old one, which is kept as superseded."""
    from arena.store import Store
    store, queued = Store(CURVES), load('queued.json')
    for submission in submissions:
        task = store.submission(submission)['task']
        before = {p.name for p in (CURVES / 'jobs/done').glob('*.json')}
        bench('grade', '--submission', submission, '--task', task, '--isolation',
              'dev_idle' if task in DEV_IDLE_TASKS else 'shared')
        new = [json.loads(p.read_text()) for p in (CURVES / 'jobs/done').glob('*.json') if p.name not in before]
        job = next((j['id'] for j in new if j.get('submission') == submission), None)
        if job:
            queued[submission] = {'job': job, 'superseded': (queued.get(submission) or {}).get('job')}
            record_queued({submission: queued[submission]})
        print(json.dumps({'regraded': submission, 'job': job}))


def rejected(record: dict) -> bool:
    """True when every shard of a suite graded no case because the grader refused the submission itself."""
    outcomes = []
    for shard in record['shards']:
        result = CURVES / 'results' / shard['job'] / 'grade' / 'grading_result.json'
        if not result.exists():
            return False
        outcomes.append((json.loads(result.read_text()).get('metrics') or {}).get('outcome'))
    return bool(outcomes) and all(outcome == 'submission_error' for outcome in outcomes)


def collect() -> None:
    """Private score per snapshot, read from the same records the formal publication uses."""
    from arena.store import Store
    store, registry, queued = Store(CURVES), load('registry.json'), load('queued.json')
    scores = {}
    for snapshot, submission in registry.items():
        meta = store.submission(submission)
        if meta.get('status') == 'invalid_submission':
            scores[snapshot] = {'submission': submission, 'score': 0.0, 'status': 'invalid_submission'}
            continue
        q = queued.get(submission) or {}
        if 'job' in q:
            path = CURVES / 'results' / q['job'] / 'score.json'
            if path.exists():
                s = json.loads(path.read_text())
                raw = (s.get('candidate') or {}).get('raw_error', s.get('raw_error'))
                scores[snapshot] = {'submission': submission, 'score': s.get('score'), 'status': s.get('status'),
                                    'raw_error': raw}
                if meta['task'] in LINEAR_TASKS and s.get('status') == 'ok' and raw is not None:
                    import arena.tasks  # noqa: F401  (operator_tasks is imported through arena.tasks)
                    from arena.operator_tasks import score_100
                    weak, strong = active_anchors(meta['task'])
                    scores[snapshot].update(score=score_100(raw, weak, strong), anchors={'weak': weak, 'strong': strong})
        elif 'suite' in q:
            record = json.loads((CURVES / 'suites' / f'{q["suite"]}.json').read_text())
            task = record['task']
            out = OUT / 'suite-scores' / f'{q["suite"]}.json'
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists() and not all((CURVES / 'jobs/done' / f'{s["job"]}.json').exists() for s in record['shards']):
                continue                                   # shards still queued, held or running
            if not out.exists() and rejected(record):
                # Every shard graded nothing because the grader refused the snapshot itself (MiniMax M4's conic test-01
                # of 12-09 had written no README.md yet): frozen then, it would have scored 0, which is what the curve
                # shows. Without this the suite reports zero cases for ever and the task never finishes grading.
                out.write_text(json.dumps({'status': 'invalid_submission', 'score': 0.0}) + '\n')
            if not out.exists() and task in CONIC_RUNTIMES:
                bench('suite-report', '--suite', q['suite'], runtime=CONIC_RUNTIMES[task])
                report = CURVES / 'suites' / f'{q["suite"]}.report.json'
                result = conic_score(json.loads(report.read_text())) if report.exists() else {'status': 'incomplete'}
                if result['status'] == 'ok':
                    out.write_text(json.dumps(result) + '\n')
            elif not out.exists() and task in EXP_TASKS:
                # the formal per-case rule on panel r2 (the scorer's default only for exponential-v3; the dual tasks'
                # program scores used it too); the snapshots skip the formal grading's quiet re-measurement of
                # CPU-limited cases (scripts/grade/exp-cpu-recheck.py), which needs an idle machine for hours
                work = OUT / 'suite-scores' / q['suite']
                subprocess.run([str(ROOT / '.venv-ops/bin/python'), str(ROOT / 'scripts/grade/exp2-suite-score.py'), '--task', task,
                                '--store', str(CURVES), '--panel-store', str(ROOT / EXP_PANEL[0]), '--panel', EXP_PANEL[1],
                                '--candidate', q['suite'], '--out', str(work), '--per-case', '--panel-r2'], cwd=ROOT,
                               capture_output=True, check=False)
                if (work / 'score.json').exists():
                    shutil.copy2(work / 'score.json', out)
            elif not out.exists():
                scorer = {'blackbox-cubature-v2': 'cubature-suite-score.py', 'trajectory-covariance-v2': 'trajectory-suite-score.py',
                          'species-tree-v3': 'species-v2-suite-score.py', 'galaxy-gravity-v4': 'galaxy-v4-suite-score.py'}[task]
                # only the suite-referenced scorers have an anchor suite (blackbox's anchor event carries none)
                extra = (['--task', task] if task == 'blackbox-cubature-v2' else
                         ['--reference', anchor_suite(task), *(['--per-group'] if task == 'galaxy-gravity-v4' else [])])
                subprocess.run([str(ROOT / '.venv-ops/bin/python'), str(ROOT / 'scripts/grade' / scorer), '--store', str(CURVES),
                                *extra, '--candidate', q['suite'], '--out', str(out)], cwd=ROOT, capture_output=True, check=False)
            if out.exists():
                s = json.loads(out.read_text())
                raw = (s.get('relative_time') if task in EXP_TASKS else
                       {'blackbox-cubature-v2': s.get('gain'), 'galaxy-gravity-v4': s.get('per_group_raw_error')}.get(
                           task, s.get('raw_error', (s.get('candidate') or {}).get('raw_error'))))
                scores[snapshot] = {'submission': submission, 'score': s.get('score'), 'status': s.get('status'), 'raw_error': raw}
        elif 'direct' in q:
            summary = CURVES / q['direct'] / 'summary.json'
            if summary.exists():
                scores[snapshot] = {'submission': submission, **ihvp_score(summary)}
    save('scores.json', scores)
    print(json.dumps({'scored': len(scores), 'registered': len(registry)}))


def ihvp_score(summary: Path) -> dict:
    """Same rule and private anchors as scripts/analyze/ihvp-v4-runs.py scores (first cg / lbfgs measurement)."""
    def mean_loss(path: Path):
        rows = json.loads(path.read_text()).get('records', [])
        ok = [r for r in rows if r['status'] == 'ok' and r.get('energy_loss') is not None]
        return (sum(r['energy_loss'] for r in ok) / len(ok) if ok and len(ok) == len(rows) else None), len(ok), len(rows)
    e0 = mean_loss(FORMAL / 'ihvp-v4/cg-private/summary.json')[0]
    e50 = mean_loss(FORMAL / 'ihvp-v4/lbfgs-private/summary.json')[0]
    loss, valid, n = mean_loss(summary)
    if loss is None:
        return {'score': 0.0, 'status': 'submission_failure', 'raw_error': None, 'valid': valid, 'cases': n}
    score = 0.0 if loss >= e0 else 50 * (e0 - loss) / (e0 - e50) if loss > e50 else 50 + 50 * (e50 - loss) / e50
    return {'score': score, 'status': 'ok', 'raw_error': loss, 'valid': valid, 'cases': n}


MINUTES = 240
MARKS = (60, 120, 180, 240)
NAMES = {'gpt-6.2-sol': 'GPT-6.2 Sol', 'gpt-6-astra': 'GPT-6 Astra', 'gpt-6.1-sol': 'GPT-6.1 Sol',
         'claude-opus-5-5': 'Claude Opus 5.5', 'hy4': 'Hunyuan 4', 'qwen4-max': 'Qwen4 Max', 'qwen3.8-max-0902': 'Qwen3.8 Max',
         'minimax-m4': 'MiniMax M4', 'kimi-k3.1-pro': 'Kimi K3.1 Pro', 'glm-5.4': 'GLM-5.4', 'glm-5.3': 'GLM-5.3',
         'minimax-m3.1-flash': 'MiniMax M3.1 Flash', 'intern-s2': 'Intern S2',
         'deepseek-flash': 'DeepSeek Flash'}
SITE = ROOT / 'dashboard'   # committed with the pages (scripts/rounds/publish-now.sh)


PUBLIC = ROOT / 'var/stores/store-public-v63'


def public_now(row: dict, anchors: dict) -> float | None:
    """A LINEAR_TASKS test's public score on the current feedback anchors, from the raw error of its public grading (the
    model saw it on the anchors of the time); None if the test did not grade cleanly."""
    import re
    import arena.tasks  # noqa: F401  (operator_tasks is imported through arena.tasks)
    from arena.operator_tasks import score_100
    log = FORMAL / 'dev-runs' / row['run'] / 'evaluations' / f'test-{row["test"]:02d}' / 'public-eval.log'
    found = re.search(r'"job": "([^"]+)"', log.read_text()) if log.exists() else None
    metrics = PUBLIC / 'results' / found.group(1) / 'grade/metrics.json' if found else None
    if not metrics or not metrics.exists():
        return None
    part = json.loads(metrics.read_text())['parts']['candidate']
    if part.get('status') != 'ok' or part.get('raw_error') is None:
        return None
    if row['task'] not in anchors:
        base = json.loads((PUBLIC / 'public-baselines' / f'{row["task"]}.json').read_text())
        anchors[row['task']] = (base['weak_raw'], base['strong_raw'])
    return score_100(part['raw_error'], *anchors[row['task']])


def cells() -> dict:
    """(task, model) -> attempt, its tests in time order (public and private score; gradable: this pipeline grades it)
    and its end (formal score). Public scores of LINEAR_TASKS are on the current feedback anchors."""
    scores, out, anchors = load('scores.json'), {}, {}
    for row in json.loads((OUT / 'inventory.json').read_text()):
        cell = out.setdefault((row['task'], row['model']), {'task': row['task'], 'model': row['model'],
                                                             'attempt': row['attempt'], 'run': row['run'], 'tests': []})
        if row.get('final'):
            cell.update(end=(row['t_s'] or MINUTES * 60) / 60, formal=row.get('formal_score'), stop=row.get('stop'))
        else:
            s = scores.get(key(row)) or {}
            gradable = row['archive_present'] and (grade_task(row) not in CHECKPOINT_TASKS or bool(row.get('checkpoint')))
            public = row.get('public_score')
            if row['task'] in LINEAR_TASKS and public is not None:
                now = public_now(row, anchors)
                public = public if now is None else now
            cell['tests'].append({'test': row['test'], 'minute': (row['t_s'] or 0) / 60, 'public': public,
                                  'public_seen': row.get('public_score'), 'private': s.get('score'), 'status': s.get('status'),
                                  'gradable': gradable})
    for cell in out.values():
        cell['tests'].sort(key=lambda t: t['minute'])
    return out


def auarc(cell: dict, minutes: int = MINUTES) -> float:
    """Area under the cell's curve over [0, minutes) divided by `minutes`: the time-weighted average score
    (AutoResearchExam's AUARC, https://benchmarks.bespokelabs.ai/autoresearchexam/), the formal score held from the
    attempt's end on."""
    grid = [i / 4 for i in range(4 * minutes)]
    return sum(at(cell, g) for g in grid) / len(grid)


def at(cell: dict, minute: float, which: str = 'private') -> float | None:
    """The score of the latest test snapshot requested by `minute` (0 before the first test); the formal score from the
    end of the attempt on. A snapshot not graded yet keeps the previous value."""
    if minute >= cell['end'] and which == 'private' and cell.get('formal') is not None:
        return cell['formal']
    value = 0.0
    for test in cell['tests']:
        if test['minute'] <= minute and test[which] is not None:
            value = test[which]
    return value


def curves_svg(title: str, subtitle: str, lines: dict[str, list[tuple[float, float]]],
               ends: dict[str, tuple[float, float]], note: str = '', minutes: int = MINUTES, ymax: int = 100,
               *, legend_order=()) -> str:
    """Step curves (x = minutes, y = 0-ymax, reference 50 dashed), one colour per model family with its older member
    dashed, and a legend; a filled dot marks the formal score at the end of the attempt."""
    present = set(lines) | set(ends)
    models = [m for m in dict.fromkeys([*legend_order, *TAGS, *sorted(present)]) if m in present]
    width, left, right, top, plot, per_row = 680, 36, 16, 46, 300, 4
    legend_top = top + plot + 30
    height = legend_top + 16 * ((len(models) + per_row - 1) // per_row) + 34
    x = lambda m: left + (width - left - right) * min(m, minutes) / minutes
    y = lambda s: top + plot - plot * max(0.0, min(float(ymax), s)) / ymax
    parts = [f'<rect width="{width}" height="{height}" fill="#fff"/>',
             f'<text x="{left}" y="17" font-size="13" font-weight="600">{html.escape(title)}</text>',
             f'<text x="{left}" y="34" font-size="11" fill="#666">{html.escape(subtitle)}</text>',
             f'<line x1="{left}" y1="{y(0)}" x2="{width - right}" y2="{y(0)}" stroke="#bbb"/>',
             f'<line x1="{left}" y1="{y(50)}" x2="{width - right}" y2="{y(50)}" stroke="#999" stroke-dasharray="4 3"/>',
             f'<line x1="{left}" y1="{y(ymax)}" x2="{width - right}" y2="{y(ymax)}" stroke="#eee"/>']
    parts += [f'<line x1="{left}" y1="{y(s)}" x2="{width - right}" y2="{y(s)}" stroke="#f1f1f1"/>'
              for s in range(10, ymax, 10) if s != 50]
    for s in (0, 25, 50, ymax):
        parts.append(f'<text x="{left - 5}" y="{y(s) + 4}" text-anchor="end" font-size="10" fill="#888">{s}</text>')
    for m in range(0, minutes + 1, 60):
        if 0 < m < minutes:
            parts.append(f'<line x1="{x(m)}" y1="{top}" x2="{x(m)}" y2="{y(0)}" stroke="#f1f1f1"/>')
        parts.append(f'<text x="{x(m)}" y="{top + plot + 15}" text-anchor="{"end" if m == minutes else "middle"}" '
                     f'font-size="10" fill="#888">{m}{" 分钟" if m == minutes else ""}</text>')
    if note:
        parts.append(f'<text x="{(left + width - right) / 2}" y="{top + plot / 2}" text-anchor="middle" font-size="13" fill="#999">'
                     f'{html.escape(note)}</text>')
    for model in models:
        colour, name = COLORS.get(model, '#6b7280'), html.escape(NAMES.get(model, model))
        dash = ' stroke-dasharray="7 4"' if model in DASHED else ''
        if model in lines:
            path = ' '.join(f'{x(m):.1f},{y(s):.1f}' for m, s in lines[model])
            parts.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2"{dash} opacity="0.92">'
                         f'<title>{name}</title></polyline>')
        if model in ends:
            m, s = ends[model]
            parts.append(f'<circle cx="{x(m):.1f}" cy="{y(s):.1f}" r="3.4" fill="{colour}">'
                         f'<title>{name}：正式成绩 {s:.1f}（{m:.0f} 分钟结束）</title></circle>')
    for i, model in enumerate(models):
        lx, ly = left + (i % per_row) * (width - left - right) / per_row, legend_top + 16 * (i // per_row)
        key = ' stroke-dasharray="6 3"' if model in DASHED else ''
        parts.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{COLORS.get(model, "#6b7280")}" '
                     f'stroke-width="2.5"{key}/>'
                     f'<text x="{lx + 23}" y="{ly}" font-size="11">{html.escape(NAMES.get(model, model))}</text>')
    parts.append(f'<text x="{left}" y="{height - 20}" font-size="10" fill="#888">每条线：到该时刻为止最后一次测试快照的私有分；'
                 '实心点：尝试结束时的正式成绩；同一系列的较旧版本同色而用虚线</text>'
                 f'<text x="{left}" y="{height - 6}" font-size="10" fill="#888">灰色横虚线：参照 50 分（满分 {ymax}）</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="sans-serif">{"".join(parts)}</svg>\n')


def on_board(task: str) -> bool:
    """False for a task whose meta.json has "board": false: it leaves the curves as it leaves the main page."""
    return json.loads((ROOT / f'tasks/{TASKS[task][0]}/meta.json').read_text()).get('board', True)


def build_curves() -> None:
    """Curves of the latest test snapshot's private score per cell, their average over the fully graded tasks per
    model, summary rows and grading progress -> curves.json and svg/."""
    # Keep the raw cells for offline analysis. Compute progress, ranks and all SVGs on the visible panel.
    all_cells = {k: v for k, v in cells().items() if k[0] not in TASKS or on_board(k[0])}
    data = {k: v for k, v in all_cells.items() if k[1] not in HIDDEN}
    summary, progress = [], {}
    order = [*TASKS, *DUAL]
    model_order = [*TAGS, *sorted({m for _, m in data} - set(TAGS))]
    for (task, model), cell in sorted(data.items(), key=lambda kv: (order.index(kv[0][0]), model_order.index(kv[0][1]))):
        gradable = [t for t in cell['tests'] if t['gradable']]
        graded = [t for t in gradable if t['private'] is not None]
        gaps = [t['public'] - t['private'] for t in graded if t['public'] is not None]
        point = lambda t: {'minute': round(t['minute'], 1), 'public': t['public'], 'private': t['private']}
        summary.append({'task': task, 'model': model, 'attempt': cell['attempt'], 'tests': len(cell['tests']),
                        'gradable': len(gradable), 'graded': len(graded), 'end_minute': round(cell['end'], 1),
                        'formal': cell.get('formal'), 'best_snapshot': max((t['private'] for t in graded), default=None),
                        'first_test_minute': round(cell['tests'][0]['minute'], 1) if cell['tests'] else None,
                        **{f'at_{m}': at(cell, m) for m in (DUAL_MARKS if task in DUAL else MARKS)},
                        'auarc': auarc(cell, DUAL_MINUTES if task in DUAL else MINUTES),
                        'first': point(graded[0]) if graded else None, 'last': point(graded[-1]) if graded else None,
                        'mean_public_minus_private': sum(gaps) / len(gaps) if gaps else None})
        done = progress.setdefault(task, [0, 0])
        done[0] += len(graded)
        done[1] += len(gradable)
    grid = [m / 2 for m in range(0, 2 * MINUTES + 1)]
    models = [m for m in TAGS if any(k[1] == m for k in data if k[0] in TASKS)]
    tasks = [t for t in TASKS if any(k[0] == t for k in data)]
    duals = [f for f in DUAL if any(k[0] == f for k in data)]
    complete = [t for t in tasks if progress[t][0] == progress[t][1]]
    average = {m: [(g, sum(at(data[(t, m)], g) for t in complete) / len(complete)) for g in grid]
               for m in models if complete and all((t, m) in data for t in complete)}
    # AUARC and the formal score, each averaged over the same fully graded tasks, to compare the two rankings
    auarc_rows = {m: {'auarc': sum(auarc(data[(t, m)]) for t in complete) / len(complete),
                      'final': sum(data[(t, m)].get('formal') or 0.0 for t in complete) / len(complete)} for m in average}
    ymax = 100   # the score scale itself, the same on every chart (user, 2026-12-15)
    svg = OUT / 'svg'
    svg.mkdir(parents=True, exist_ok=True)
    legend_order = current_model_order(ROOT)
    for task in tasks + duals:
        dual = task in DUAL
        family, version = (task, dual_version(task)) if dual else TASKS[task]
        minutes = DUAL_MINUTES if dual else MINUTES
        grid = [m / 2 for m in range(0, 2 * minutes + 1)]
        here = [m for m in model_order if (task, m) in data]
        started = progress[task][0] > 0
        # each line ends with its attempt (the dot there is the formal score); a cell whose snapshots are all still
        # ungraded has no line yet, while one that requested no test stays at 0 until its end
        drawn = [m for m in here if not any(t['gradable'] for t in data[(task, m)]['tests'])
                 or any(t['gradable'] and t['private'] is not None for t in data[(task, m)]['tests'])]
        lines = {m: [(g, at(data[(task, m)], g)) for g in grid if g < data[(task, m)]['end']]
                 + [(data[(task, m)]['end'], at(data[(task, m)], data[(task, m)]['end']))] for m in drawn} if started else {}
        ends = {m: (data[(task, m)]['end'], data[(task, m)]['formal']) for m in here if data[(task, m)].get('formal') is not None}
        graded, gradable = progress[task]
        subtitle = (f'题目版本 {version} · 协议 v6.3 · 迭代设置 · {"只含实验（程序）部分 · " if dual else ""}'
                    f'已评 {graded} / {gradable} 个测试快照' + ('' if graded == gradable else '（评分进行中）'))
        (svg / f'{task}.svg').write_text(curves_svg(f'{family} · test-time scale{"（实验部分）" if dual else ""}', subtitle,
                                                    lines, ends, '' if started else '快照评分进行中，尚无已评快照', minutes,
                                                    ymax, legend_order=legend_order))
    (svg / 'average.svg').write_text(curves_svg(
        f'test-time scale · {len(complete)} 题平均', f'协议 v6.3 · 迭代设置 · 只含快照已全部评完的题（{len(complete)} / {len(tasks)}）',
        average, {}, '' if average else '尚无评完的题', MINUTES, ymax, legend_order=legend_order))
    save('curves.json', {'tasks': tasks, 'dual': duals, 'complete': complete, 'progress': progress, 'models': models,
                         'marks': list(MARKS),
                         'summary': summary,
                         'average_at': {m: {str(g): s for g, s in pts if g in MARKS} for m, pts in average.items()},
                         'auarc': auarc_rows,
                         'cells': {f'{t}/{m}': c for (t, m), c in all_cells.items()}})
    print(json.dumps({'cells': len(data), 'tasks': len(tasks), 'complete': complete, 'average_models': len(average)}))


def export() -> None:
    """The curves for the pages: dashboard/assets/scale/<family>.svg and average.svg, and dashboard/scale.json, which
    scripts/site/build_task_pages.py and build_dashboard.py read."""
    curves = load('curves.json')
    target = SITE / 'assets/scale'
    target.mkdir(parents=True, exist_ok=True)
    pending_reruns = {family for family in ('conic',)
                      if any('进行中' in (r.get('notes_md') or '') for g in json.loads((ROOT / 'tasks' / family / 'meta.json').read_text())
                             ['result_groups'][:1] for r in g['results'] if r.get('setting') == '迭代')}
    tasks = {}
    for task in curves['tasks']:
        family, version = TASKS[task]
        shutil.copy2(OUT / 'svg' / f'{task}.svg', target / f'{family}.svg')
        graded, gradable = curves['progress'][task]
        notes = []
        if task in CHECKPOINT_TASKS:
            notes.append('只评每个检查点（' + '、'.join(map(str, CHECKPOINTS)) + ' 分钟）时最新的快照，曲线在检查点上是准确的'
                         + ('；在固定的三分之一实例（按锥族与参照是否解出分层）上评，0 分点与参照解出率取同一批实例上的值'
                            if task in CONIC_RUNTIMES else '') + '。')
        if task in RESCORED_TASKS:
            notes.append('本题此后换了参照：快照分按现行参照的锚点由原始误差重算，与正式成绩一致。')
        if task == 'exponential-v3':
            notes.append('快照不做正式评分中的 CPU 复查（需要长时间空闲的机器）。')
        if family in pending_reruns:
            notes.append('本题的迭代格正在重跑（12-01 修复了测试反馈的换算）；重跑出结果后，曲线换成新的尝试。')
        if graded < gradable:
            notes.append(f'评分进行中：已评 {graded} / {gradable} 个快照；未评的快照沿用此前最后一个已评快照的分数。')
        tasks[family] = {'task': task, 'version': version, 'svg': f'assets/scale/{family}.svg', 'graded': graded,
                         'gradable': gradable, 'notes': notes,
                         'rows': [{k: r[k] for k in ('model', 'attempt', 'tests', 'gradable', 'graded', 'first_test_minute',
                                                     'end_minute', 'formal', 'first', 'last', 'auarc', *(f'at_{m}' for m in MARKS))}
                                  for r in curves['summary'] if r['task'] == task]}
    for family in curves.get('dual', []):
        shutil.copy2(OUT / 'svg' / f'{family}.svg', target / f'{family}.svg')
        graded, gradable = curves['progress'][family]
        notes = ['只画实验（程序）部分：快照按该格提交的程序任务在私有集上评分，规则与正式程序分相同；理论部分不在曲线上，'
                 '结束处的实心点是该格的程序分。不计入各题平均。']
        if family == 'exponential-dual':
            notes.append('只评每个检查点（' + '、'.join(map(str, CHECKPOINTS)) + ' 分钟）时最新的快照；'
                         '快照不做正式评分中的 CPU 复查。')
        if graded < gradable:
            notes.append(f'评分进行中：已评 {graded} / {gradable} 个快照；未评的快照沿用此前最后一个已评快照的分数。')
        tasks[family] = {'task': family, 'version': dual_version(family), 'svg': f'assets/scale/{family}.svg',
                         'graded': graded, 'gradable': gradable, 'notes': notes, 'dual': True, 'marks': list(DUAL_MARKS),
                         'rows': [{k: r[k] for k in ('model', 'attempt', 'tests', 'gradable', 'graded', 'first_test_minute',
                                                     'end_minute', 'formal', 'first', 'last', 'auarc', *(f'at_{m}' for m in DUAL_MARKS))}
                                  for r in curves['summary'] if r['task'] == family]}
    shutil.copy2(OUT / 'svg/average.svg', target / 'average.svg')
    families = {t: TASKS[t][0] for t in curves['tasks']}
    scored = curves.get('auarc', {})
    ranks = {k: {m: i + 1 for i, m in enumerate(sorted(scored, key=lambda m: -scored[m][k]))} for k in ('auarc', 'final')}
    data = {'generated': subprocess.run(['date', '+%Y-%m-%d %H:%M'], capture_output=True, text=True).stdout.strip(),
            'marks': list(MARKS), 'names': {m: name for m, name in NAMES.items() if m not in HIDDEN},
            'intro': ('迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分'
                      '（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，'
                      '画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。'
                      'AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：'
                      '同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。'),
            'average': {'svg': 'assets/scale/average.svg', 'tasks': [families[t] for t in curves['complete']],
                        'pending': [families[t] for t in curves['tasks'] if t not in curves['complete']],
                        'rows': [{'model': m, **{f'at_{int(float(k))}': v for k, v in pts.items()},
                                  **curves.get('auarc', {}).get(m, {}),
                                  **({'auarc_rank': ranks['auarc'][m], 'final_rank': ranks['final'][m]} if m in ranks['auarc'] else {})}
                                 for m, pts in curves['average_at'].items()]},
            'tasks': tasks}
    (SITE / 'scale.json').write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({'exported': len(tasks), 'average_tasks': data['average']['tasks']}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('inventory', 'register', 'grade', 'rerun', 'spare', 'release', 'regrade', 'collect',
                                            'curves', 'export'))
    parser.add_argument('tasks', nargs='*')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--queue-only', action='store_true', help='grade: only queue the jobs (for spare)')
    args = parser.parse_args()
    tasks = args.tasks or list(TASKS)
    if args.command == 'inventory':
        inventory()
    elif args.command == 'register':
        register(tasks)
    elif args.command == 'grade':
        grade(tasks, args.workers, args.queue_only)
    elif args.command == 'rerun':
        if not args.tasks:
            parser.error('rerun requires at least one finished attempt log')
        rows = rerun_rows(args.tasks)
        tasks = sorted({grade_task(r) for r in rows})
        with (OUT / 'register.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            register(tasks, rows)
        grade(tasks, args.workers, args.queue_only, rows)
    elif args.command == 'spare':
        spare(tasks, args.workers)
    elif args.command == 'release':
        release()
    elif args.command == 'curves':
        build_curves()
    elif args.command == 'export':
        export()
    elif args.command == 'regrade':   # TASK... are submission ids here
        regrade(args.tasks)
    else:
        collect()


if __name__ == '__main__':
    main()
