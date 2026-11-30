"""conic r2 tuning on the 145 public feedback cases (tasks/conic/references/r2/SELECTION.md).

Each run freezes a settings directory as a submission of var/stores/store-public-conic and grades it as a one-shard,
non-priority suite with the public-feedback runtime, image, per-case limits and checker -- the iterative tests'
measurement, one run per case -- grading only its own job. Outputs: var/stores/store-public-conic/r2-tuning/.

  grid           the 12 configs, three at a time
  one LABEL REP  one run of one config
  repeat LABEL   runs 2 and 3 of a config
  report         one line per run
  source DIR LABEL  one run of any submission directory

Usage: PYTHONPATH=. conic-r2-sweep.py grid|one|repeat|report"""
import json
import os
import shutil
import subprocess
import sys
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['FRONTIERAM_RUNTIME'] = str(ROOT / '.runtime-conic-v3-public')
STORE = ROOT / 'var/stores/store-public-conic'
OUT = STORE / 'r2-tuning'
SOURCE = ROOT / 'tasks/conic/references/r2/clarabel'
CONFIGS = {f'tol{t}-{m}-it{i}': {'TOL': t, 'METHOD': m, 'MAX_ITER': i}
           for t in ('1e-9', '3e-9', '1e-8') for m in ('auto', 'faer') for i in (200, 400)}


def source(label: str) -> Path:
    target = OUT / 'sources' / label
    if not target.exists():
        shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns('.deps', 'build_manifest.json', '__pycache__'))
        (target / 'tuning.sh').write_text(''.join(f'{k}={v}\n' for k, v in CONFIGS[label].items()))
    return target


def one(label: str, rep: int, src: Path | None = None) -> None:
    import arena.tasks  # noqa: F401
    from arena.cli import cmd_suite, run_workers
    from arena.public_eval import conic_rows
    from arena.public_v63 import report_from
    from arena.runtime import load_runtime
    from arena.store import Store, write_json
    from arena.tasks import TASKS, tar_directory

    out = OUT / f'{label}-rep{rep}.json'
    if out.exists():
        return
    task, store, runtime = TASKS['conic'], Store(STORE), load_runtime()
    submission, directory = store.new_submission('conic', {'origin': 'conic r2 tuning', 'label': f'{label} rep{rep}'})
    tar_directory((src or source(label)).resolve(), directory / 'incoming.tar')
    stage = directory / 'stage'
    task.stage(runtime, directory / 'incoming.tar', stage)
    shutil.move(stage / 'source.tar', directory / 'source.tar')
    shutil.move(stage / 'source_manifest.json', directory / 'source_manifest.json')
    shutil.rmtree(stage)
    (directory / 'incoming.tar').unlink()
    store.update_submission(submission, status='frozen')
    record = cmd_suite(Namespace(store=STORE, task='conic', shards=1, slots=None, isolation='shared', hold=False,
                                 cases=None, reference=False, submission=submission, priority=False, cap_s=None))
    run_workers(Namespace(store=STORE, drain=True, task=['conic'], workers=1), job_ids=[s['job'] for s in record['shards']])
    report = report_from(task, store, record, {}, [])
    rows, missing = conic_rows(store, record)
    write_json(out, {'label': label, 'rep': rep, 'config': CONFIGS.get(label), 'suite': record['id'], 'submission': submission,
                     'total': report.get('total'), 'categories': report.get('categories'), 'missing_shards': missing,
                     'cases': rows})
    print(json.dumps({'event': 'graded', 'label': label, 'rep': rep, 'total': report.get('total')}), flush=True)


def spawn(label: str, rep: int) -> None:
    subprocess.run([sys.executable, __file__, 'one', label, str(rep)], cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT)})


def report() -> None:
    for path in sorted(OUT.glob('*-rep*.json')):
        r = json.loads(path.read_text())
        t = r.get('total') or {}
        print(f"{r['label']:22s} rep{r['rep']} passed={t.get('passed')}/{t.get('cases')} wrong={t.get('wrong')} "
              f"timeout={t.get('timeout')} crash={t.get('crash')}")


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'one':
        one(sys.argv[2], int(sys.argv[3]))
    elif mode == 'source':  # any submission directory, e.g. the weak HiGHS anchor on the public cases
        one(sys.argv[3], 1, Path(sys.argv[2]))
    elif mode == 'repeat':
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda rep: spawn(sys.argv[2], rep), (2, 3)))
    elif mode == 'grid':
        OUT.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda label: spawn(label, 1), CONFIGS))
    else:
        report()
