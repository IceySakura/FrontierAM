"""ihvp-sequence v4 r3 tuning on the public pool (tasks/ihvp-sequence/references/r3/SELECTION.md).

  run     (n is the mean Hessian-vector products per step of a per-sequence budget) timing at 50 and 100, the largest ladder budget predicted within 21.6 s (stepping down
          while the longest sequence exceeds 24 s), selection on public E, three repeats of the winner and one r1 run
  report  one line per run

Outputs under var/stores/store-v63/ihvp-v4/r2-tuning/ (selection.json at the end). Grade leases, four at a time.
Usage: PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal ihvp-r2-sweep.py run|report"""
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'var/stores/store-v63/ihvp-v4/r3-tuning'
SOURCE = ROOT / 'tasks/ihvp-sequence/references/r3/source'
R1 = ROOT / 'tasks/ihvp-sequence/references/r1'
# references/r3/SELECTION.md: the ladder, the 20.0 s prediction line and the 22.5 s recheck line
LADDER = [25, 50, 75, 100, 150, 200, 300, 400]
PREDICTED, LIMIT, WORKERS = 20.0, 22.5, 3
# references/r3/SELECTION.md with its revision v2: 8 deflated CG + 9 Nystrom + 3 L-BFGS = 20 configurations.
CONFIGS = ([{'method': 'dcg', 'rank': r, 'update': u} for r in (10, 20, 40, 80) for u in ('step', 'phase')]
           + [{'method': 'nystrom', 'rank': r, 'refresh_every': f} for r in (16, 32, 64) for f in (1, 5, 'phase')]
           + [{'method': 'lbfgs', 'memory': m} for m in (6, 12, 24)])


def name(cfg: dict, n: int | None = None, rep: int = 0) -> str:
    parts = [cfg['method']] + [f'{k}{v}' for k, v in sorted(cfg.items()) if k != 'method']
    return '-'.join(parts + ([f'n{n}'] if n else []) + ([f'rep{rep}'] if rep else []))


def stats(out: Path) -> dict | None:
    if not (out / 'summary.json').exists():
        return None
    rows = json.loads((out / 'summary.json').read_text()).get('records', [])
    ok = [r for r in rows if r['status'] == 'ok' and r.get('energy_loss') is not None]
    walls = [r['wall_s'] for r in rows if r.get('wall_s') is not None]
    return {'n': len(rows), 'valid': len(ok), 'E': sum(r['energy_loss'] for r in ok) / len(ok) if ok and len(ok) == len(rows) else None,
            'max_wall': max(walls) if walls else None, 'mean_wall': sum(walls) / len(walls) if walls else None}


def grade(jobs: list[tuple[str, Path]]) -> dict:
    import arena.tasks  # noqa: F401
    from arena.cli import context, placement_for
    from arena.slots import Broker
    from arena.tasks import TASKS

    layout, _, _ = context()
    broker, task = Broker(layout), TASKS['ihvp-sequence-v4']

    def one(job):
        label, source = job
        out = OUT / f'{label}-public'
        if stats(out) is None:
            shutil.rmtree(out, ignore_errors=True)
            with broker.acquire('grade', task.grade_memory, f'ihvp r3 {label}', isolation='shared') as lease:
                task.run_grader(source, out, placement_for(lease, layout), split='public')
        result = stats(out)
        print(json.dumps({'event': 'graded', 'run': label, **(result or {})}), flush=True)
        return label, result

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return dict(pool.map(one, jobs))


def source(cfg: dict, n: int, rep: int = 0) -> tuple[str, Path]:
    label = name(cfg, n, rep)
    target = OUT / 'sources' / label
    if not target.exists():
        shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns('__pycache__'))
        (target / 'config.json').write_text(json.dumps({**cfg, 'mean_hvps': n}) + '\n')
    return label, target


def feasible(result: dict | None) -> bool:
    return bool(result) and result['E'] is not None and result['max_wall'] <= LIMIT


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    timing = grade([source(cfg, n) for cfg in CONFIGS for n in (50, 100)])
    budget = {}
    for cfg in CONFIGS:
        w50, w100 = timing[name(cfg, 50)], timing[name(cfg, 100)]
        if not (w50 and w100 and w50['max_wall'] and w100['max_wall']):
            continue
        slope = max((w100['max_wall'] - w50['max_wall']) / 50, 1e-9)
        intercept = w50['max_wall'] - 50 * slope
        fits = [n for n in LADDER if intercept + slope * n <= PREDICTED]
        if fits:
            budget[name(cfg)] = (cfg, fits[-1])
    results = {}
    pending = dict(budget)
    while pending:
        done = grade([source(cfg, n) for cfg, n in pending.values()])
        nxt = {}
        for key, (cfg, n) in pending.items():
            result = done[name(cfg, n)]
            if result and result['E'] is not None and result['max_wall'] > LIMIT and LADDER.index(n) > 0:
                nxt[key] = (cfg, LADDER[LADDER.index(n) - 1])
            elif feasible(result):
                results[key] = (cfg, n, result)
        pending = nxt
    ranked = sorted(results.values(), key=lambda item: (item[2]['E'], item[2]['mean_wall']))
    selection = {'budgets': {k: n for k, (_, n) in budget.items()},
                 'candidates': [{'config': cfg, 'mean_hvps': n, **res} for cfg, n, res in ranked]}
    for cfg, n, _ in ranked[:1]:
        while True:
            repeats = grade([source(cfg, n, rep) for rep in (1, 2, 3)])
            if all(feasible(r) for r in repeats.values()) or LADDER.index(n) == 0:
                break
            n = LADDER[LADDER.index(n) - 1]
            grade([source(cfg, n)])
        selection['winner'] = {'config': cfg, 'mean_hvps': n, 'base': stats(OUT / f'{name(cfg, n)}-public'),
                               'repeats': repeats, 'repeats_ok': all(feasible(r) for r in repeats.values())}
    selection['r1'] = grade([('r1-reference', R1)])['r1-reference']
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=1) + '\n')
    print(json.dumps({'event': 'selection_done', 'winner': selection.get('winner', {}).get('config')}), flush=True)


def report() -> None:
    for path in sorted(OUT.glob('*-public')):
        result = stats(path)
        if result:
            print(f"{path.name[:-7]:55s} valid={result['valid']:2d}/{result['n']} E={result['E'] if result['E'] is None else round(result['E'], 5)}"
                  f" max_wall={result['max_wall']:.1f} mean_wall={result['mean_wall']:.1f}")


if __name__ == '__main__':
    {'run': run, 'report': report}[sys.argv[1]]()
