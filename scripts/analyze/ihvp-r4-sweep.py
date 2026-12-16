"""Public-only POD-CG selection. See references/r4/SELECTION.md.

Run `dev` under with_lease.py --kind dev --pin --memory-gib 2, then
`public` directly: all grading calls share one grade lease, serially.
Neither command changes the installed solver or any task registration.
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean

from arena.tasks import TASKS

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / 'tasks/ihvp-sequence'
R4 = FAMILY / 'references/r4'
TASK = TASKS['ihvp-sequence-v4']
METHODS = ('E1', 'E2', 'E4', 'E8', 'I1', 'I2', 'I4', 'S2', 'S4')


def grid(n):
    return min(512, max(8, 2 * int(n / 2)))


def source(directory, method, n):
    config = {'metric': method[0], 'rank': int(method[1]), 'phase_boost': method.endswith('+'), 'mean_hvps': n}
    directory.mkdir()
    shutil.copyfile(R4 / 'source/solver.py', directory / 'solver.py')
    (directory / 'config.json').write_text(json.dumps(config) + '\n')
    return directory


def save(stage, results):
    (R4 / f'{stage}.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


def dev():
    """Use the published sample client, pointing its mount at the host-side service."""
    sys.path.insert(0, str(FAMILY / 'versions/v4/samples'))
    import run_sample

    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='ihvp-r4-', dir=R4) as tmp:
        root = Path(tmp)
        mount, stop = TASK.dev_service(root)
        if not stop:
            raise RuntimeError('v4 sample service unavailable')
        try:
            run_sample.SERVICE = Path(mount[1].split('src=')[1].split(',')[0])

            def sample(case, src):
                sys.argv = ['run_sample.py', case, str(src)]
                with contextlib.redirect_stdout(io.StringIO()):
                    run_sample.main()
                return json.loads((run_sample.SERVICE / 'results' / f'{case}.json').read_text())

            smoke = sample('smoke', source(root / 'smoke', 'E2', 32))
            if not smoke['valid'] or smoke['mean_energy_loss'] > 1e-18:
                raise RuntimeError('smoke failed')
            result = {'smoke': smoke['mean_energy_loss'], 'pilot': [], 'trials': []}
            print('smoke', result['smoke'], flush=True)

            def measure(method, n):
                with tempfile.TemporaryDirectory(dir=root) as folder:
                    src = source(Path(folder) / 'source', method, n)
                    runs = [sample(name, src) for name in ('sample_01', 'sample_02')]
                valid = all(r['valid'] for r in runs)
                row = {'method': method, 'N': n,
                       'E': fmean(r['mean_energy_loss'] for r in runs) if valid else None,
                       'max_wall_s': max(r['wall_seconds'] for r in runs),
                       'mean_wall_s': fmean(r['wall_seconds'] for r in runs),
                       'hvps': sum(r['hvp_vectors'] for r in runs)}
                print(json.dumps(row), flush=True)
                return row

            n = 32
            while True:
                pilot = measure('E2', n)
                result['pilot'].append(pilot)
                if pilot['E'] is not None:
                    break
                if n == 8:
                    raise RuntimeError('invalid sample pilot')
                n //= 2
            n = grid(n * 11 / pilot['max_wall_s'])
            trials = result['trials']

            def ranking():
                valid = (r for r in trials if r['E'] is not None)
                return sorted(valid, key=lambda r: (r['E'], int(r['method'][1]), r['method']))

            for method in METHODS:
                trials.append(measure(method, n))
            for base in ranking()[:2]:
                trials.append(measure(base['method'] + '+', n))
            leaders = {}
            for trial in ranking():
                leaders.setdefault(trial['method'][:2], trial['method'])
            result['finalists'] = list(leaders.values())[:2]
            print('finalists', result['finalists'], flush=True)
            result['elapsed_s'] = time.monotonic() - start
            save('dev', result)
        finally:
            stop()


def feasible(row):
    return (row['status'] == 'ok' and row['sequences'] == 15 and row['E'] is not None
            and row['max_wall_s'] <= 24 and row['max_peak_rss_mib'] <= 256)


def choose(trials):
    # If a point was repeated, both runs must pass and have identical loss.
    valid = [r for r in trials if feasible(r) and all(
        feasible(s) and s['E'] == r['E'] for s in trials
        if (s['method'], s['N']) == (r['method'], r['N']))]
    return min(valid, key=lambda r: (r['E'], r['N'], int(r['method'][1]), r['method']), default=None)


def public():
    from arena.cli import context, placement_for

    layout, broker, _ = context()
    with broker.acquire('grade', TASK.grade_memory, 'ihvp r4 POD public', isolation='shared') as lease:
        sweep(placement_for(lease, layout))


def sweep(placement):
    samples = json.loads((R4 / 'dev.json').read_text())
    a, b = samples['finalists']
    dev_rows = {r['method']: r for r in samples['trials']}
    trials = []
    result = {'trials': trials, 'elapsed_s': 0.0}

    def grade(method, n=None):
        label = method if n is None else f'{method}-{n}'
        print('grading', label, flush=True)
        with tempfile.TemporaryDirectory(prefix='ihvp-r4-', dir=R4) as tmp:
            base = Path(tmp)
            src = TASK.reference_dir(method) if n is None else source(base / 'source', method, n)
            start = time.monotonic()
            summary = TASK.run_grader(src, base / 'out', placement, split='public')
            elapsed = time.monotonic() - start
        if summary['status'] == 'infrastructure_failure':
            raise RuntimeError(f"{label} unmeasured: {summary.get('reason')}")
        row = {k: summary.get(k) for k in ('status', 'sequences', 'mean_wall_s', 'max_wall_s', 'max_peak_rss_mib')}
        row.update(method=method, E=summary['raw_error'], elapsed_s=elapsed)
        if n is not None:
            row['N'] = n
            trials.append(row)
        else:
            result[method] = row
        result['elapsed_s'] += elapsed
        save('public', result)
        print(json.dumps(row), flush=True)
        return row

    def scale(row, target):
        wall = row['max_wall_s'] if row.get('status', 'ok') == 'ok' else None
        return grid(row['N'] * target / (wall or 30))

    first = grade(a, scale(dev_rows[a], 17.5))
    strong = grade('strong')
    if not feasible(first) or first['max_wall_s'] < 21:
        n = scale(first, 22)
        if n != first['N']:
            first = grade(a, n)
    ratio = dev_rows[a]['max_wall_s'] / dev_rows[b]['max_wall_s']
    grade(b, scale(first, 22 * ratio))
    weak = grade('weak')
    if result['elapsed_s'] + samples['elapsed_s'] < 34 * 60:
        for method in (a, b):
            attempts = [r for r in trials if r['method'] == method]
            if not any(map(feasible, attempts)):
                n = scale(attempts[-1], 20)
                if n not in {r['N'] for r in attempts}:
                    grade(method, n)
                break
        else:
            best = choose(trials)
            grade(best['method'], best['N'])

    winner = choose(trials)
    result['winner'] = winner
    if (winner and weak['status'] == strong['status'] == 'ok' and
            weak['sequences'] == strong['sequences'] == 15 and weak['E'] > strong['E'] > 0):
        e, u, w = winner['E'], weak['E'], strong['E']
        result['public_score'] = max(0, 50 * (u - e) / (u - w)) if e >= w else 100 - 50 * e / w
    save('public', result)
    print('winner', winner, 'public score', result.get('public_score'), flush=True)


if __name__ == '__main__':
    {'dev': dev, 'public': public}[sys.argv[1]]()
