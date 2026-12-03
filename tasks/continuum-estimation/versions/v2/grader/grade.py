"""continuum-estimation v2 grader. Runs in the task container as root; the submission runs as UID 1000.

Usage: grade.py CASES SUBMISSION OUT [--case-limit 60] [--scope private|public-feedback]

CASES holds <case>/input.json and <case>/truth.json (readable by root only); SUBMISSION is the source tree. For each
case: a fresh copy of the source in /workspace/submission owned by UID 1000, a fresh /workspace/inputs/input.json, an
empty /workspace/result and TMPDIR, then `/bin/sh /workspace/submission/run.sh` as UID 1000 with the bundled runtime
first on PATH, one thread and a wall limit of --case-limit seconds including start-up (the process group is killed at
the limit). The output must be /workspace/result/output.json, at most 64 KiB, exactly {"estimate": <finite number>}:
no other field, no duplicate key, no boolean, no string.

Per-case loss |z - t| / max(1, |t|) clipped to [1e-12, 1]; raw metric R = 12 + mean log10 loss (lower is better,
0 = every case right to 12 digits). Any invalid, missing, late or failed case makes the submission invalid
(submission_failure), as in v1. Writes per_case.csv and summary.json to OUT.
"""
import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import time

from pathlib import Path

CANDIDATE_UID = 1000
RUNTIME = '/opt/continuum-runtime'
FLOOR = 1e-12


def demote() -> None:
    os.setgid(CANDIDATE_UID)
    os.setgroups([])
    os.setuid(CANDIDATE_UID)


def reset(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    os.chown(path, CANDIDATE_UID, CANDIDATE_UID)


def read_estimate(path: Path) -> float:
    if not path.is_file() or path.is_symlink():
        raise ValueError('missing output.json')
    if path.stat().st_size > 64 * 1024:
        raise ValueError('output.json larger than 64 KiB')

    def pairs(items):
        keys = [k for k, _ in items]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate key')
        return dict(items)

    obj = json.loads(path.read_text(), object_pairs_hook=pairs,
                     parse_constant=lambda name: (_ for _ in ()).throw(ValueError(f'invalid constant {name}')))
    if not isinstance(obj, dict) or set(obj) != {'estimate'}:
        raise ValueError('output must be exactly {"estimate": number}')
    value = obj['estimate']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('estimate is not a finite number')
    return float(value)


def run_case(case: Path, source: Path, limit: float) -> dict:
    workspace = Path('/workspace')
    submission, inputs, result, scratch = (workspace / 'submission', workspace / 'inputs', workspace / 'result',
                                           Path('/tmp/candidate'))
    shutil.rmtree(submission, ignore_errors=True)
    shutil.copytree(source, submission, symlinks=False)
    for root, dirs, files in os.walk(submission):
        for name in dirs + files:
            os.chown(os.path.join(root, name), CANDIDATE_UID, CANDIDATE_UID)
    os.chown(submission, CANDIDATE_UID, CANDIDATE_UID)
    for path in (inputs, result, scratch):
        reset(path)
    shutil.copy(case / 'input.json', inputs / 'input.json')
    os.chmod(inputs / 'input.json', 0o644)
    env = {'PATH': f'{workspace}/runtime/bin:/usr/local/bin:/usr/bin:/bin', 'HOME': str(scratch), 'TMPDIR': str(scratch),
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
    row = {'case': case.name, 'estimate': None, 'loss': None, 'status': 'ok', 'reason': ''}
    start = time.monotonic()
    proc = subprocess.Popen(['/bin/sh', str(submission / 'run.sh')], cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True, preexec_fn=demote)
    try:
        _, err = proc.communicate(timeout=limit)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        code, err = None, b''
    try:   # nothing of the candidate's may outlive its case
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    row['wall_s'] = round(time.monotonic() - start, 3)
    if code is None:
        return {**row, 'status': 'timeout', 'reason': f'timeout: wall limit {limit:g} s'}
    if code != 0:
        return {**row, 'status': 'crash', 'reason': f'nonzero exit {code}: {err.decode(errors="replace").strip()[-200:]}'}
    try:
        estimate = read_estimate(result / 'output.json')
    except Exception as error:  # noqa: BLE001 - every unreadable output is an invalid output
        return {**row, 'status': 'invalid_output', 'reason': str(error)[:200]}
    truth = json.loads((case / 'truth.json').read_text())['truth']
    loss = min(1.0, max(FLOOR, abs(estimate - truth) / max(1.0, abs(truth))))
    return {**row, 'estimate': estimate, 'loss': loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cases', type=Path)
    parser.add_argument('submission', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--case-limit', type=float, default=60.0)
    parser.add_argument('--scope', default='private')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not Path('/workspace/runtime').exists():
        os.symlink(RUNTIME, '/workspace/runtime')
    rows = []
    if not (args.submission / 'run.sh').is_file():
        summary = {'status': 'submission_failure', 'reason': 'no run.sh in the submission', 'cases': 0}
    else:
        for case in sorted(p for p in args.cases.iterdir() if (p / 'input.json').is_file()):
            rows.append(run_case(case, args.submission, args.case_limit))
        failed = [r for r in rows if r['status'] != 'ok']
        raw = 12.0 + sum(math.log10(r['loss']) for r in rows if r['loss'] is not None) / len(rows) if rows else None
        summary = {'status': 'submission_failure' if failed else 'ok', 'scope': args.scope,
                   'partition': 'feedback' if args.scope == 'public-feedback' else 'scored', 'cases': len(rows),
                   'failures': len(failed), 'raw_error': None if failed else raw,
                   'mean_loss': None if failed else sum(r['loss'] for r in rows) / len(rows),
                   'max_wall_s': max((r['wall_s'] for r in rows), default=None),
                   'reason': f'{len(failed)} of {len(rows)} cases failed; first {failed[0]["case"]}: '
                             f'{failed[0]["status"]} {failed[0]["reason"]}' if failed else None,
                   'per_case': [{'case_id': r['case'], 'status': r['status'], 'loss': r['loss'], 'reason': r['reason'],
                                 'elapsed_seconds': r['wall_s']} for r in rows]}
    with (args.out / 'per_case.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['case', 'status', 'estimate', 'loss', 'wall_s', 'reason'])
        writer.writeheader()
        writer.writerows({k: r.get(k) for k in writer.fieldnames} for r in rows)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
