"""Run continuum-estimation programs (model submissions or references) on a directory of cases inside the task image
and record their estimates: a design tool for v2, not the formal grader (no Landlock/seccomp sandbox, one container
per program, a fresh result directory per case, 60 s per case).

Must run under a slot-broker lease (scripts/ops/with_lease.py): the containers take the lease's cores ($LEASE_CPUSET).

Usage: run_batch.py --cases SPLIT_DIR --out OUT.json [--image TAG] NAME=SOURCE_DIR ...
       (SPLIT_DIR holds case_*/input.json; OUT.json gains {NAME: {case: {estimate, wall_s, error}}}, kept across runs)
"""
import argparse
import json
import os
import subprocess
import tempfile

from pathlib import Path

IMAGE = 'frontieram-continuum-estimation:amd64-1.0.1-r1'
INNER = r'''
import json, os, shutil, subprocess, sys, time
from pathlib import Path
cases = sorted(p.name for p in Path('/cases').iterdir() if (p / 'input.json').exists())
shutil.rmtree('/workspace/submission', ignore_errors=True)
shutil.copytree('/src', '/workspace/submission')
if not os.path.exists('/workspace/runtime'):
    os.symlink('/opt/continuum-runtime', '/workspace/runtime')
env = {**os.environ, 'PATH': '/workspace/runtime/bin:' + os.environ['PATH'], 'OMP_NUM_THREADS': '1',
       'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
out = {}
for case in cases:
    for d in ('/workspace/inputs', '/workspace/result', '/tmp/case'):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs('/workspace/inputs'); os.makedirs('/tmp/case')
    shutil.copy(f'/cases/{case}/input.json', '/workspace/inputs/input.json')
    start, row = time.monotonic(), {'estimate': None, 'error': None}
    try:
        done = subprocess.run(['/bin/sh', '/workspace/submission/run.sh'], cwd='/workspace', env={**env, 'TMPDIR': '/tmp/case'},
                              capture_output=True, text=True, timeout=60)
        if done.returncode:
            row['error'] = f'exit {done.returncode}: {done.stderr.strip()[-200:]}'
        else:
            value = json.loads(Path('/workspace/result/output.json').read_text())['estimate']
            row['estimate'] = float(value)
    except subprocess.TimeoutExpired:
        row['error'] = 'timeout'
    except Exception as error:
        row['error'] = repr(error)[:200]
    row['wall_s'] = round(time.monotonic() - start, 3)
    out[case] = row
Path('/out/result.json').write_text(json.dumps(out))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--image', default=IMAGE)
    parser.add_argument('programs', nargs='+')
    args = parser.parse_args()
    cpuset = os.environ['LEASE_CPUSET']
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for item in args.programs:
        name, source = item.split('=', 1)
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / 'inner.py').write_text(INNER)
            subprocess.run(['docker', 'run', '--rm', '--network', 'none', f'--cpuset-cpus={cpuset}', '--memory=2g',
                            '-v', f'{Path(source).resolve()}:/src:ro', '-v', f'{args.cases.resolve()}:/cases:ro',
                            '-v', f'{scratch}:/out', args.image, '/opt/continuum-runtime/bin/python3', '/out/inner.py'],
                           check=True)
            results[name] = json.loads((Path(scratch) / 'result.json').read_text())
        args.out.write_text(json.dumps(results, indent=1) + '\n')
        failed = sum(r['estimate'] is None for r in results[name].values())
        print(json.dumps({'program': name, 'cases': len(results[name]), 'failed': failed,
                          'wall_s': round(sum(r['wall_s'] for r in results[name].values()), 1)}), flush=True)


if __name__ == '__main__':
    main()
