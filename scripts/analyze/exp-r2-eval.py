"""One public evaluation of an exponential-v3 panel-member candidate for the r2 panel (independent literature member).

The source directory is frozen as a submission of var/stores/store-public-exp2 and graded as a one-shard, non-priority
suite with the public-feedback seal (43 cases, image, limits and accuracy checks of the iterative tests), grading only
its own job. Each case is compared with the fastest member of the frozen panel on the same public measurement
(suite-exponential-v2-20261109T080413Z-5a0343). Output: OUT_DIR/LABEL.json and one summary line.

Usage: PYTHONPATH=. exp-r2-eval.py SOURCE_DIR LABEL OUT_DIR [SUITE (summarise an already graded run)]"""
import json
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['FRONTIERAM_EXP3_SEAL'] = str(ROOT / '.runtime-exp3-public')
STORE = ROOT / 'var/stores/store-public-exp2'
PANEL_SUITE = 'suite-exponential-v2-20261109T080413Z-5a0343'


def panel_best(store, cases: list[str]) -> dict:
    from arena.public_eval import exp2_parts
    parts, _ = exp2_parts(store, json.loads((STORE / 'suites' / f'{PANEL_SUITE}.json').read_text()))
    best = {}
    for case in cases:
        times = {m: p['aggregates'][case]['time_seconds'] for m, p in parts.items()
                 if case in p['aggregates'] and p['aggregates'][case].get('all_repeats_valid')}
        member = min(times, key=times.get) if times else None
        best[case] = {'member': member, 'seconds': times.get(member), 'members': times}
    return best


def main(source: Path, label: str, out_dir: Path, suite: str | None = None) -> None:
    import arena.tasks  # noqa: F401
    from arena.cli import cmd_suite, run_workers
    from arena.public_eval import exp2_parts
    from arena.runtime import load_runtime
    from arena.store import Store
    from arena.tasks import TASKS, tar_directory

    task, store, runtime = TASKS['exponential-v3'], Store(STORE), load_runtime()
    if suite:  # summarise an already graded run
        record = json.loads((STORE / 'suites' / f'{suite}.json').read_text())
        return summarise(store, record, label, out_dir)
    submission, directory = store.new_submission(task.name, {'origin': 'exponential r2 panel candidate', 'label': label})
    tar_directory(source.resolve(), directory / 'incoming.tar')
    stage = directory / 'stage'
    task.stage(runtime, directory / 'incoming.tar', stage)
    shutil.move(stage / 'source.tar', directory / 'source.tar')
    shutil.move(stage / 'source_manifest.json', directory / 'source_manifest.json')
    shutil.rmtree(stage)
    (directory / 'incoming.tar').unlink()
    store.update_submission(submission, status='frozen')
    record = cmd_suite(Namespace(store=STORE, task=task.name, shards=1, slots=None, isolation='shared', hold=False,
                                 cases=None, reference=False, submission=submission, priority=False, cap_s=None))
    run_workers(Namespace(store=STORE, drain=True, task=[task.name], workers=1), job_ids=[s['job'] for s in record['shards']])
    summarise(store, record, label, out_dir)


def summarise(store, record: dict, label: str, out_dir: Path) -> None:
    from arena.public_eval import exp2_parts

    submission = record['submission']
    parts, missing = exp2_parts(store, record)
    mine = (parts.get('candidate') or {}).get('aggregates', {})
    manifest = json.loads((ROOT / '.runtime-exp3-public/data/manifest.json').read_text())
    cases = [c['id'] for c in manifest.get('cases', manifest)]
    best = panel_best(store, cases)
    rows = {}
    for case in cases:
        agg = mine.get(case) or {}
        ok = bool(agg.get('all_repeats_valid'))
        t, b = agg.get('time_seconds'), best[case]['seconds']
        rows[case] = {'valid': ok, 'reason': agg.get('reason'), 'seconds': t, 'panel_best_seconds': b,
                      'panel_best_member': best[case]['member'], 'ratio': t / b if ok and t and b else None,
                      'max_cpu_seconds': agg.get('max_cpu_seconds'), 'memory_bytes': agg.get('memory_bytes')}
    valid = [r for r in rows.values() if r['valid']]
    summary = {'label': label, 'submission': submission, 'suite': record['id'], 'missing_shards': missing,
               'status': (parts.get('candidate') or {}).get('status'), 'reasons': (parts.get('candidate') or {}).get('reasons'),
               'cases': len(rows), 'valid': len(valid), 'faster_than_panel': sum(1 for r in valid if r['ratio'] and r['ratio'] < 1),
               'mean_case_score': sum(100 / (1 + r['ratio']) if r['valid'] and r['ratio'] else 0 for r in rows.values()) / len(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{label}.json').write_text(json.dumps({**summary, 'rows': rows}, indent=1) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
