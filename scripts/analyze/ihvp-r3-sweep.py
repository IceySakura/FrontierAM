"""ihvp-sequence v4 r3 tuning on the public pool (tasks/ihvp-sequence/references/r3/SELECTION.md).

  run     Measure the HVP ladder up to the 20 s cutoff; recheck the winner three times at 22.5 s.
  report  one line per run

Outputs under var/stores/store-v63/ihvp-v4/r3-tuning/rev3/. Three shared grade leases at most.
Usage: PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal python3 scripts/analyze/ihvp-r3-sweep.py run|report"""
import hashlib
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'var/stores/store-v63/ihvp-v4/r3-tuning/rev3'
SOURCE = ROOT / 'tasks/ihvp-sequence/references/r3/source'
LOCK = ROOT / '.runtime-ops/ihvp-sequence-v4/lock.json'
LADDER = [25, 50, 75, 100, 150, 200, 300, 400]
SCREEN, LIMIT, WORKERS = 20.0, 22.5, 3
CONFIGS = ([{'method': 'dcg', 'rank': r, 'update': u} for r in (10, 20, 40, 80) for u in ('step', 'phase')]
           + [{'method': 'gcrodr', 'rank': r, 'restart': m} for r in (10, 20, 40) for m in (20, 40)]
           + [{'method': 'nystrom', 'rank': r, 'refresh_every': f} for r in (16, 32, 64) for f in (1, 5, 'phase')]
           + [{'method': 'lbfgs', 'memory': m} for m in (6, 12, 24)])


def name(cfg: dict, n: int | None = None, rep: int = 0) -> str:
    parts = [cfg['method']] + [f'{k}{v}' for k, v in sorted(cfg.items()) if k != 'method']
    return '-'.join(parts + ([f'n{n}'] if n else []) + ([f'rep{rep}'] if rep else []))


def source_hash(folder: Path) -> str:
    """Same path and byte ordering as the v4 evaluator's source_sha."""
    digest = hashlib.sha256()
    for p in sorted(folder.rglob('*')):
        if p.is_file() and not {'__pycache__', '.git', '.venv'}.intersection(p.parts):
            digest.update(str(p.relative_to(folder)).encode())
            digest.update(p.read_bytes())
    return digest.hexdigest()


def check_steps(records, config):
    """Independently account for every column, including warm starts, setup and probes."""
    spent = 0
    ranks = []
    if len(records) != 50:
        raise ValueError('incomplete sequence')
    for t, row in enumerate(records):
        diag = row['diagnostics']
        if any(diag.get(key) != value for key, value in config.items()):
            raise ValueError(f'solver options differ from frozen grid at step {t}')
        budget = (config['mean_hvps'] * 50 - spent) // (50 - t)
        if not (row['step'] == t and diag['allowance'] == budget and 0 <= row['hvp_vectors'] == diag['hvps'] <= budget):
            raise ValueError(f'inconsistent HVP count at step {t}')
        if not diag['guard_hit']:
            if config['method'] == 'dcg' and config['update'] == 'phase' and diag['refreshed'] and not diag['phase_changed']:
                raise ValueError('DCG refreshed outside a phase boundary')
            if config['method'] == 'nystrom':
                f = config['refresh_every']
                expected = diag['phase_changed'] or (f != 'phase' and t % f == 0)
                if expected != diag['refreshed']:
                    raise ValueError('wrong sketch refresh schedule')
        if not 0 <= diag['effective_rank'] <= config.get('rank', config.get('memory')):
            raise ValueError('rank exceeds the chosen cap')
        ranks.append(diag['effective_rank'])
        spent += row['hvp_vectors']
    return spent, max(ranks)


def stats(out: Path, src: Path | None = None) -> dict | None:
    if not (out / 'summary.json').exists():
        return None
    summary = json.loads((out / 'summary.json').read_text())
    run = out / 'run'
    manifest = json.loads((run / 'run_manifest.json').read_text())
    if src and manifest['sources']['candidate'] != source_hash(src):
        raise ValueError(f'{out.name}: stale source, use a fresh run directory')
    lock = json.loads(LOCK.read_text())
    if manifest['data_fingerprint'] != lock['data_manifest_sha256']['public']:
        raise ValueError(f'{out.name}: wrong split or stale public data')
    rows = summary['records']
    if (len({r['case'] for r in rows}) != 15 or len(rows) != 15 or manifest['full_cases'] != 15
            or any(r['status'] not in ('ok', 'submission_failure') for r in rows)):
        raise ValueError(f'{out.name}: unmeasured, check grading infrastructure')
    config = json.loads((src / 'config.json').read_text()) if src and (src / 'config.json').exists() else None
    guard_hit, hvps, rank = False, 0, 0
    for r in rows:
        if r['status'] != 'ok':
            continue
        raw = json.loads((run / f'{r["case"]}__candidate__r0.json').read_text())
        if config:
            count, effective = check_steps(raw['records'], config)
            if count != raw['hvp_calls']:
                raise ValueError('HVP total disagrees with grader')
            rank = max(rank, effective)
            guard_hit |= any(t['diagnostics']['guard_hit'] for t in raw['records'])
        hvps += raw['hvp_calls']
    valid = [r for r in rows if r['status'] == 'ok' and math.isfinite(r['energy_loss'])]
    walls = [r['wall_s'] for r in rows if r['wall_s'] is not None]
    return {'n': len(rows), 'valid': len(valid), 'E': fmean(r['energy_loss'] for r in valid) if len(valid) == 15 else None,
            'max_wall': max(walls, default=None), 'mean_wall': fmean(walls) if walls else None,
            'max_rss': summary['max_peak_rss_mib'], 'hvps': hvps, 'max_effective_rank': rank,
            'guard_hit': guard_hit, 'runtime': manifest['runtime_fingerprint']}


def grade(jobs: list[tuple[str, Path]]) -> dict:
    import arena.tasks  # noqa: F401
    from arena.cli import context, placement_for
    from arena.tasks import TASKS

    layout, broker, _ = context()
    task = TASKS['ihvp-sequence-v4']

    def one(job):
        label, source = job
        out = OUT / f'{label}-public'
        result = stats(out, source)
        if result is None:
            if out.exists():
                out.rename(out.with_name(out.name + '-incomplete-' + str(out.stat().st_mtime_ns)))
            with broker.acquire('grade', task.grade_memory, f'ihvp r3 {label}', isolation='shared') as lease:
                status = task.run_grader(source, out, placement_for(lease, layout), split='public')
            result = stats(out, source)
            if result is None:
                raise RuntimeError(f'{label}: unmeasured: {status.get("reason")}')
        print(json.dumps({'event': 'graded', 'run': label, **result}), flush=True)
        return label, result

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return dict(pool.map(one, jobs))


def source(cfg: dict, n: int, rep: int = 0) -> tuple[str, Path]:
    label = name(cfg, n, rep)
    target = OUT / 'sources' / label
    config = {**cfg, 'mean_hvps': n}
    if not target.exists():
        shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns('__pycache__'))
        (target / 'config.json').write_text(json.dumps(config) + '\n')
    if (json.loads((target / 'config.json').read_text()) != config
            or any((target / p.name).read_bytes() != p.read_bytes() for p in SOURCE.glob('*.py'))):
        raise ValueError(f'{label}: archived source differs from current solver')
    return label, target


def feasible(result, limit=SCREEN):
    return (result['E'] is not None and not result['guard_hit'] and result['max_wall'] is not None
            and result['max_wall'] <= limit and result['max_rss'] is not None and result['max_rss'] <= 256)


def choose(results):
    best = min(result['E'] for result in results)
    return min((r for r in results if r['E'] - best < 1e-6), key=lambda r: (r['hvps'], name(r['config'])))


def run() -> None:
    from arena.tasks import TASKS

    OUT.mkdir(parents=True, exist_ok=True)
    task = TASKS['ihvp-sequence-v4']
    controls = [('cg-reference', task.reference_dir('weak')), ('r1-reference', task.reference_dir('strong'))]
    pending = [(cfg, 50) for cfg in CONFIGS]
    measured, results = {}, {}
    while pending:
        measured.update(grade([source(cfg, n) for cfg, n in pending]))
        nxt = []
        for cfg, n in pending:
            result = measured[name(cfg, n)]
            if feasible(result):
                results[name(cfg)] = {'config': cfg, 'mean_hvps': n, **result}
                if n >= 50 and n < LADDER[-1]:
                    nxt.append((cfg, LADDER[LADDER.index(n) + 1]))
            elif n == 50:
                nxt.append((cfg, 25))
        pending = nxt
    selection = {}
    while results:
        winner = choose(results.values())
        cfg, n = winner['config'], winner['mean_hvps']
        repeats = grade([source(cfg, n, rep) for rep in (1, 2, 3)])
        measured.update(repeats)
        if all(feasible(r, LIMIT) and (r['E'], r['hvps']) == (winner['E'], winner['hvps']) for r in repeats.values()):
            selection['winner'] = {**winner, 'repeats': repeats}
            break
        del results[name(cfg)]
        if n > LADDER[0]:
            lower = LADDER[LADDER.index(n) - 1]
            if name(cfg, lower) not in measured:
                measured.update(grade([source(cfg, lower)]))
            base = measured[name(cfg, lower)]
            if feasible(base):
                results[name(cfg)] = {'config': cfg, 'mean_hvps': lower, **base}
    controls = grade(controls)
    if len({r['runtime'] for r in (*measured.values(), *controls.values())}) != 1:
        raise ValueError('different runtime fingerprints')
    weak, incumbent = controls['cg-reference'], controls['r1-reference']
    if weak['E'] is None or incumbent['E'] is None or not weak['E'] > incumbent['E'] > 0:
        raise ValueError('public controls unmeasured or out of order')
    selection.update(cg=weak, r1=incumbent, trials=measured, candidates=sorted(results.values(), key=lambda r: r['E']))
    selection['eligible_for_private'] = bool(selection.get('winner') and selection['winner']['E'] < incumbent['E'])
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=1) + '\n')
    print(json.dumps({'event': 'selection_done', 'winner': selection.get('winner'),
                      'eligible_for_private': selection['eligible_for_private']}), flush=True)


def report() -> None:
    for path in sorted(OUT.glob('*-public')):
        result = stats(path)
        if result:
            print(f"{path.name[:-7]:55s} valid={result['valid']:2d}/{result['n']} E={result['E'] if result['E'] is None else round(result['E'], 5)}"
                  f" max_wall={result['max_wall']:.1f} mean_wall={result['mean_wall']:.1f}")


if __name__ == '__main__':
    {'run': run, 'report': report}[sys.argv[1]]()
