"""Public-only experiment driver. Invoke dev under with_lease; public directly."""
import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean

from arena.tasks import TASKS


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FAMILY = HERE.parents[1]
RAW = ROOT / 'var/raw/ihvp-v4-r5'
TASK = TASKS['ihvp-sequence-v4']
CASES = ('sample_01', 'sample_02')


def dump(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def trial(name, n):
    """Compact grid names: method-window-predictor-boost[-blocks-extra]."""
    method, k, pred, boost, *rest = name.split('-')
    blocks, extra = (map(int, rest) if rest else (8, 0))
    assert method in ('warm', 'joint', 'aug') and pred in ('last', 'corr', 'slope', 'ls')
    assert int(k) in (1, 2, 4, 8) and float(boost) in (1., 1.75, 2., 3., 4., 6., 8.)
    assert blocks in (0, 4, 8, 16) and extra in (0, 1, 2)
    return dict(n=n, method=method, window=int(k), predictor=pred,
                boost=float(boost), blocks=blocks, extra=extra)


def materialize(directory, config):
    directory.mkdir()
    shutil.copyfile(HERE / 'source/solver.py', directory / 'solver.py')
    dump(directory / 'config.json', config)
    return directory


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dev(n, names):
    """Use the official sample client pointed at the host sample service."""
    sys.path.insert(0, str(FAMILY / 'versions/v4/samples'))
    import run_sample

    start = time.monotonic()
    root = Path(tempfile.mkdtemp(prefix='r5-dev-', dir=RAW))
    print('samples', root.name, flush=True)
    mount, stop = TASK.dev_service(root)
    if not stop:
        raise RuntimeError('v4 sample service unavailable')
    try:
        run_sample.SERVICE = Path(mount[1].split('src=')[1].split(',')[0])

        def sample(case, directory):
            sys.argv = ['run_sample.py', case, str(directory)]
            with contextlib.redirect_stdout(io.StringIO()):
                run_sample.main()
            report = json.loads((run_sample.SERVICE / 'results' / f'{case}.json').read_text())
            dump(directory.parent / f'{case}.json', report)
            return report

        smoke = sample('smoke', materialize(root / 'smoke', trial('joint-4-ls-2', n)))
        print('smoke', smoke['valid'], smoke['mean_energy_loss'], flush=True)
        if not smoke['valid'] or smoke['mean_energy_loss'] > 1.e-18:
            raise RuntimeError('smoke failed')
        results = {'smoke': smoke['mean_energy_loss'], 'trials': []}
        for name in names:
            config = trial(name.rstrip('+'), n)
            if name.endswith('+'):
                config['trace'] = True
            work = root / name
            work.mkdir()
            src = materialize(work / 'source', config)
            runs = [sample(case, src) for case in CASES]
            valid = all(r['valid'] and r['hvp_vectors'] <= 50*n for r in runs)
            losses = [r['mean_energy_loss'] for r in runs]
            row = dict(name=name.rstrip('+'), n=n, sha256=digest(src / 'solver.py'), valid=valid,
                       E=fmean(losses) if valid else None, losses=losses,
                       max_wall_s=max(r['wall_seconds'] for r in runs),
                       hvps=[r['hvp_vectors'] for r in runs])
            results['trials'].append(row)
            results['elapsed_s'] = time.monotonic() - start
            dump(root / 'dev.json', results)
            print(json.dumps(row), 'elapsed_s', round(results['elapsed_s'], 1), flush=True)
    finally:
        stop()
    return results['trials']


def refine(first):
    """Refine the two leading chronological CG windows, staying at 16 points."""
    rows = json.loads((RAW / first / 'dev.json').read_text())['trials']
    rows.extend(dev(36, ('aug-2-last-2', 'aug-1-last-2-0-1', 'aug-1-last-2-4-1',
                         'aug-2-last-2-8-1', 'aug-4-last-2-4-1')))

    def leaders(candidates):
        def key(row):
            cfg = trial(row['name'], row['n'])
            return row['E'], sum(row['hvps']), cfg['window'] + cfg['extra'], row['name']

        # Distinct bases; only the best phase multiplier survives for each.
        best = {}
        for row in sorted((r for r in candidates if r['valid']), key=key):
            mode, k, pred, _, *rest = row['name'].split('-')
            best.setdefault((mode, k, pred, *rest), row['name'])
        return list(best.values())[:2]

    def boost(name, value):
        fields = name.split('-')
        fields[3] = str(value)
        return '-'.join(fields)

    a, b = leaders(rows)
    rows.extend(dev(36, (boost(a, 3), boost(a, 4), boost(b, 3))))
    final = leaders(dev(68, leaders(rows)))
    print('public finalists', *final, flush=True)


def valid(row, deadline=24.):
    return (row['status'] == 'ok' and row['sequences'] == 15 and
            row['E'] is not None and math.isfinite(row['E']) and row['E'] >= 0 and
            row['max_wall_s'] is not None and row['max_wall_s'] <= deadline and
            row['max_peak_rss_mib'] is not None and row['max_peak_rss_mib'] <= 256)


def choose(rows):
    def passes(row):
        others = (x for x in rows if (x['method'], x['n']) == (row['method'], row['n']))
        return all(valid(x) and x['E'] == row['E'] for x in others)

    return min((row for row in rows if passes(row)),
               key=lambda x: (x['E'], x['n'], x['config']['window'], x['method']), default=None)


def score(e, u, w):
    if not u > w > 0:
        return None
    if e >= u:
        return 0.
    return 50 * (u - e) / (u - w) if e >= w else 100 - 50 * e / w


def public(a=None, b=None, *, complete=None):
    from arena.cli import context, placement_for

    layout, broker, _ = context()
    with broker.acquire('grade', TASK.grade_memory, 'ihvp r5 selection',
                        isolation='shared', timeout=7200) as lease:
        previous = None
        if complete is None:
            root = Path(tempfile.mkdtemp(prefix='r5-public-', dir=RAW))
        else:
            if Path(complete).name != complete or not complete.startswith('r5-public-'):
                raise ValueError('expected an r5 public run directory name')
            root = RAW / complete
            previous = json.loads((root / 'public.json').read_text())
            a, b = previous['finalists']
        print('public', root.name, flush=True)
        sweep(root, placement_for(lease, layout), a, b, previous)


def sweep(root, placement, a, b, previous):
    # Read our own development totals only, never individual grader outputs.
    if previous is None:
        prior_s = sum(json.loads(path.read_text())['elapsed_s'] for path in RAW.glob('r5-dev-*/dev.json'))
        results = dict(sample_s=prior_s, finalists=[a, b], trials=[])
    else:
        results = previous
        prior_s = previous['elapsed_total_s']
    start = time.monotonic()
    attempts = results['trials']
    summary_path = root / 'public.json'

    def elapsed():
        return prior_s + time.monotonic() - start

    def grade(method, n=None):
        label = method if n is None else f'{method}-{n}'
        base = root / label
        base.mkdir()
        config = None
        if method == 'CG':
            src = TASK.reference_dir('weak')
        elif method == 'r1':
            src = FAMILY / 'references/r1'
        else:
            config = trial(method, n)
            src = materialize(base / 'source', config)
        print('grading', label, flush=True)
        begin = time.monotonic()
        summary = TASK.run_grader(src, base / 'out', placement, split='public')
        row = {key: summary.get(key) for key in (
            'status', 'sequences', 'mean_wall_s', 'max_wall_s', 'max_peak_rss_mib')}
        row.update(method=method, E=summary.get('raw_error'), elapsed_s=time.monotonic() - begin)
        row['passes_24'] = valid(row)
        if n is not None:
            row.update(n=n, config=config, sha256=digest(src / 'solver.py'))
            attempts.append(row)
        else:
            results[method] = row
        results['winner'] = choose(attempts)
        results['elapsed_total_s'] = elapsed()
        dump(summary_path, results)
        print(json.dumps(row), 'total_s', round(elapsed(), 1), flush=True)
        if row['status'] == 'infrastructure_failure':
            raise RuntimeError(f'{label}: unmeasured (infrastructure failure)')
        return row

    if previous is None:
        first = grade(a, 68)
        strong = grade('r1')
        weak = grade('CG')
        for n in (60, 52, 44, 36, 28):
            if valid(first) or elapsed() > 37*60:
                break
            first = grade(a, n)
        if valid(first) and b is not None and elapsed() <= 37*60:
            grade(b, first['n'])
        best = choose(attempts)
        if best and best['n'] == 68 and elapsed() <= 37*60:
            grade(best['method'], 76)
    else:
        # Optional fourth point: the *other* finalist at the fixed challenge
        # budget. Never rerun a near miss looking for a faster timing.
        strong, weak = results['r1'], results['CG']
        challengers = [r for r in attempts if r['n'] == 76]
        eligible = {r['method'] for r in attempts if r['n'] == 68 and valid(r)}
        if (elapsed() > 37*60 or len(challengers) != 1 or valid(challengers[0])
                or eligible != {a, b} or any(r['sha256'] != digest(HERE / 'source/solver.py')
                                            for r in attempts)):
            raise ValueError('ineligible for the optional second challenge point')
        other, = eligible - {challengers[0]['method']}
        dump(root / 'first-pass.json', results)
        results.pop('score', None)
        grade(other, 76)
    winner = choose(attempts)
    if winner and valid(weak, 30.) and valid(strong, 30.):
        results['score'] = score(winner['E'], weak['E'], strong['E'])
    dump(summary_path, results)
    print('winner', winner, 'public_score', results.get('score'), flush=True)


if __name__ == '__main__':
    RAW.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == 'dev':
        dev(int(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1] == 'refine':
        refine(sys.argv[2])
    elif sys.argv[1] == 'public':
        public(*sys.argv[2:])
    elif sys.argv[1] == 'complete':
        public(complete=sys.argv[2])
    else:
        sys.exit('expected dev N METHODS..., refine FIRST_DIR, public A [B] or complete PUBLIC_DIR')
