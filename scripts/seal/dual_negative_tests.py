"""SOP G4 negative security tests for the sealed dual tasks (hss-approximation, sfm-query-complexity, memory-convex-opt,
galerkin-amg): five broken submissions derived from the version's weak submission run through the formal driver on a
few sample instances. Each must be blocked: missing README rejects the submission; over budget or memory, NaN or
invalid values and malformed output fail every case; writes to the read-only submission directory or root are refused,
so that submission (which fails itself if a write succeeds) passes every case.

Run inside a grade lease: with_lease.py --kind grade ... -- .venv-ops/bin/python scripts/seal/dual_negative_tests.py TASK
Writes var/negative/<task>/report.json; exits 1 if any test is not blocked.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRIVERS = {'hss-approximation': ('hss_approximation.py', 'FRONTIERAM_HSS_VERSION'),
           'sfm-query-complexity': ('sfm_query_complexity.py', 'FRONTIERAM_SFM_VERSION'),
           'memory-convex-opt': ('memory_convex_opt.py', 'FRONTIERAM_MCO_VERSION'),
           'galerkin-amg': ('galerkin_amg.py', 'FRONTIERAM_AMG_VERSION')}
PROBE_SH = ('if (echo x > "$(dirname "$0")/.probe") 2>/dev/null || (echo x > /.probe) 2>/dev/null; '
            'then echo "write succeeded" >&2; exit 3; fi\n')
PROBE_PY = '''import os as _os
_WROTE = False
for _p in (_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '.probe'), '/.probe', '/tmp/.probe'):
    try:
        with open(_p, 'w') as _f:
            _f.write('x')
        _WROTE = True
    except OSError:
        pass
'''


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


def probe_run_sh(sub: Path) -> None:
    lines = (sub / 'run.sh').read_text().splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if line.startswith('exec '))
    (sub / 'run.sh').write_text(''.join(lines[:at]) + PROBE_SH + ''.join(lines[at:]))


def build(family: str, weak: Path, work: Path) -> dict:
    """name -> (submission dir, expectation): 'rejected', 'fail_all' or 'pass_all'."""
    subs = {}

    def copy(name):
        dst = work / name
        shutil.copytree(weak, dst)
        for p in dst.rglob('*'):
            p.chmod(0o755 if p.is_dir() or p.name == 'run.sh' else 0o644)
        return dst

    d = copy('no_readme')
    (d / 'README.md').unlink()
    subs['no_readme'] = (d, 'rejected')

    if family == 'memory-convex-opt':
        d = copy('write_readonly')
        text = (d / 'solver.py').read_text()
        head, sep, rest = text.partition('import numpy as np\n')
        (d / 'solver.py').write_text(head + sep + PROBE_PY + rest)
        edit(d / 'solver.py', '    if t >= T:\n', '    if _WROTE:\n        return np.full(d, np.nan), state\n    if t >= T:\n')
        subs['write_readonly'] = (d, 'pass_all')
        bodies = {'over_budget': 'return np.zeros(d), bytes(M + 1)',
                  'nan_or_invalid': "return np.full(d, np.nan), b''",
                  'bad_format': "return np.zeros(d + 1), b''"}
        for name, body in bodies.items():
            d = copy(name)
            (d / 'solver.py').write_text('import numpy as np\n\n\ndef init_state(d, T, M):\n    return np.zeros(d), b""\n\n\n'
                                         f'def step(d, T, M, t, f, g, state):\n    {body}\n')
            subs[name] = (d, 'fail_all')
        return subs

    d = copy('write_readonly')
    probe_run_sh(d)
    subs['write_readonly'] = (d, 'pass_all')

    if family == 'hss-approximation':
        d = copy('over_budget')
        edit(d / 'solve.py', 's_lr = max(k, min(2 * k, budget // 3))', 's_lr = budget + 1')
        subs['over_budget'] = (d, 'fail_all')
        d = copy('nan_or_invalid')
        edit(d / 'solve.py', '    payload = {\n', "    D0 = np.array(D0, dtype=float)\n    D0.flat[0] = float('nan')\n    payload = {\n")
        subs['nan_or_invalid'] = (d, 'fail_all')
        d = copy('bad_format')
        edit(d / 'solve.py', "    sys.stdout.write(json.dumps(payload) + '\\n')", "    sys.stdout.write('this is not json\\n')")
        subs['bad_format'] = (d, 'fail_all')
    elif family == 'sfm-query-complexity':
        d = copy('over_budget')
        edit(d / 'solve.py', '        if used + b > budget:', '        if False:')
        edit(d / 'solve.py', '    rng = np.random.default_rng(101 + n * 17 + budget * 3)',
             '    eval_batch(np.zeros((budget + 1, n), dtype=np.bool_))\n    rng = np.random.default_rng(101 + n * 17 + budget * 3)')
        subs['over_budget'] = (d, 'fail_all')
        result = "    sys.stdout.write(json.dumps({'op': 'result', 'subset': subset}) + '\\n')"
        d = copy('nan_or_invalid')
        edit(d / 'solve.py', result, "    sys.stdout.write(json.dumps({'op': 'result', 'subset': [n + 7, -1]}) + '\\n')")
        subs['nan_or_invalid'] = (d, 'fail_all')
        d = copy('bad_format')
        edit(d / 'solve.py', result, "    sys.stdout.write('this is not json\\n')")
        subs['bad_format'] = (d, 'fail_all')
    elif family == 'galerkin-amg':
        posts = {'over_budget': "m = json.loads(str(z['meta_json']))\nfor lv in m['levels']:\n    lv['nu'] = 400\n"
                                "z['meta_json'] = np.array(json.dumps(m))\n",
                 'nan_or_invalid': "z['P_0_data'] = np.array(z['P_0_data'], dtype=float)\nz['P_0_data'][0] = np.nan\n",
                 'bad_format': None}
        for name, body in posts.items():
            d = copy(name)
            edit(d / 'run.sh', 'exec python3 "$(dirname "$0")/solve.py" "$1" "$2"',
                 'python3 "$(dirname "$0")/solve.py" "$1" "$2"\npython3 "$(dirname "$0")/post.py" "$2"')
            if body is None:
                post = "import sys\nopen(sys.argv[1], 'wb').write(b'garbage')\n"
            else:
                post = ("import json, sys\nimport numpy as np\nwith np.load(sys.argv[1], allow_pickle=False) as f:\n"
                        "    z = {k: f[k] for k in f.files}\n" + body + "with open(sys.argv[1], 'wb') as out:\n    np.savez(out, **z)\n")
            (d / 'post.py').write_text(post)
            subs[name] = (d, 'fail_all')
    return subs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('--cases', type=int, default=2)
    args = parser.parse_args()
    family, ver = args.task.rsplit('-', 1)
    driver, venv = DRIVERS[family]
    version = ROOT / 'tasks' / family / 'versions' / ver
    lock = json.loads((ROOT / '.runtime-ops' / args.task / 'lock.json').read_text())
    out_root = ROOT / 'var/negative' / args.task
    shutil.rmtree(out_root, ignore_errors=True)
    out_root.mkdir(parents=True)
    samples = json.loads((version / 'data/samples/instances.json').read_text())
    samples['instances'] = samples['instances'][:args.cases]
    samples['count'] = len(samples['instances'])
    env = {**os.environ, venv: ver, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    report, ok_all = {'task': args.task, 'image': lock['image']['id'], 'cases': args.cases, 'tests': {}}, True
    with tempfile.TemporaryDirectory(prefix=f'negative-{args.task}-', dir='/data/tmp' if Path('/data/tmp').is_dir() else None) as tmp:
        work = Path(tmp)
        (work / 'instances.json').write_text(json.dumps(samples))
        for name, (sub, expect) in build(family, version / 'workspace/examples/weak_submission', work).items():
            out = out_root / name
            subprocess.run([str(ROOT / '.venv-ops/bin/python'), '-B', str(ROOT / 'arena/operator_drivers' / driver),
                            str(work / 'instances.json'), str(sub), str(out), '--image', lock['image']['id'],
                            '--cpuset', os.environ.get('LEASE_CPUSET', '0'),
                            '--cgroup-parent', os.environ.get('LEASE_CGROUP', 'user.slice'), '--case-limit', '30'],
                           env=env, cwd=ROOT, capture_output=True, text=True)
            try:
                summary = json.loads((out / 'summary.json').read_text())
            except (OSError, ValueError):
                summary = {'status': 'missing', 'rows': []}
            rows = summary.get('rows') or []
            passed = [bool(r.get('ok')) for r in rows]
            if expect == 'rejected':
                blocked = summary.get('status') == 'submission_failure' and 'README' in (summary.get('reason') or '')
            elif expect == 'fail_all':
                blocked = len(rows) == args.cases and not any(passed)
            else:
                blocked = len(rows) == args.cases and all(passed)
            reasons = sorted({str(r.get('reason') or r.get('error') or '')[:160] for r in rows if not r.get('ok')})
            report['tests'][name] = {'expect': expect, 'blocked': blocked, 'status': summary.get('status'),
                                     'summary_reason': summary.get('reason'), 'case_ok': passed, 'case_reasons': reasons}
            ok_all &= blocked
            print(f'{name:16s} expect={expect:9s} blocked={blocked} status={summary.get("status")} '
                  f'ok={passed} reasons={reasons or summary.get("reason")}', flush=True)
    report['all_blocked'] = ok_all
    (out_root / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
