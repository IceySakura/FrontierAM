"""Replay a fixture (or local anchor) through the frozen v3 public evaluator."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
V3 = TASK / 'versions/v3'
sys.path.insert(0, str(V3 / 'generation'))
import amg_core as core

PROGRAMS = {'weak': TASK / 'references/r1/weak', 'strong': TASK / 'references/r3/strong',
            **{name: HERE / name for name in ('B2', 'B3', 'C1', 'C2')}}


def run(job):
    name, case, ref_s = job
    A = core.generate_instance(case)
    if core.csr_sha256(A) != case['matrix_sha256']:
        raise RuntimeError(f"Frozen matrix hash mismatch: {case['id']}")
    cap, budget = case['n_coarse_max'], case['gamma_max']
    limit = min(30., max(5., 1.5 * ref_s)) if ref_s is not None else 30.
    row = {k: case[k] for k in ('id', 'split', 'family', 'regime', 'gamma_max', 'matrix_sha256')}
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / 'input.npz', Path(tmp) / 'output.npz'
        core.save_input_npz(inp, A, cap, budget)
        t0 = time.monotonic()
        try:
            p = subprocess.run([PROGRAMS[name] / 'run.sh', inp, out], cwd=tmp, text=True,
                               capture_output=True, timeout=limit, check=True)
            row['solve_s'] = round(time.monotonic() - t0, 5)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            row.update(ok=False, reason=str(e) + ': ' + str(e.stderr)[-1000:],
                       solve_s=round(time.monotonic() - t0, 5), log10_kappa=core.ERROR_CAP)
        else:
            row.update(core.evaluate_hierarchy(A, out, n_coarse_max=cap, gamma_max=budget))
            if name in ('B2', 'B3', 'C1', 'C2'):
                row['trace'] = json.loads(p.stdout)
        row['time_limit_s'] = limit
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=PROGRAMS)
    p.add_argument('--splits', nargs='+', choices=('samples', 'public'), default=['samples', 'public'])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    cases = [c for split in args.splits
             for c in json.loads((V3 / 'data' / split / 'instances.json').read_text())['instances']]
    anchors = HERE / 'runs'
    ref = {} if args.name == 'strong' else {
        r['id']: r['solve_s'] for r in json.loads((anchors / 'strong.json').read_text())['rows']}
    jobs = [(args.name, c, None if args.name == 'strong' else ref[c['id']]) for c in cases]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for r in pool.map(run, jobs):
            rows.append(r)
            print(f"{r['id']}  {r['solve_s']:.3f}s  {r.get('reason') or 'ok'}", flush=True)
    summary = {}
    for split in args.splits:
        part = [r for r in rows if r['split'] == split]
        summary[split] = {'count': len(part), 'failures': sum(not r['ok'] for r in part),
                          **core.aggregate(part)}
    out = args.output or anchors / f'{args.name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'program': args.name, 'summary': summary, 'rows': rows},
                              ensure_ascii=False, allow_nan=False, indent=1) + '\n')
    print(summary)


if __name__ == '__main__':
    main()
