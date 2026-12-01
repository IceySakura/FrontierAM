"""Grader of polarization-demosaicking v4, run as root inside the task container (arena/operator_drivers/polarization_v4.py
starts it).

For each scene of SCENES (a JSON list of {"id", "seed", "bound_mse", "truth_sha256"}, readable by root only) the scene is
drawn with generator.make_scene(seed); its truth must hash to truth_sha256 (the generator and NumPy are those the bounds
were computed with). The submission's reconstruct(mosaic, sigma_n) runs in a fresh process as UID 1000 with the CPU and
memory limits below and sees only the mosaic and sigma_n. The scene's raw value is R = max(0, ln(MSE / bound_mse)): how
many e-folds the estimate's mean squared error is above the scene's lower bound (grader/bound.py). The submission's raw
error is the mean of R over the scenes; any failed scene (error, invalid output, CPU limit) makes the submission fail, and
so does a mean of ln(MSE / bound) below BELOW_BOUND, which no estimator reaches from the mosaics alone.

Outputs in OUT: per_scene.csv (the v3 layout read by the feedback: dataset__scene ids, status, and R in the mean_rmse
column), summary.json and verdict.json.

Usage: grade.py SCENES SUBMISSION OUT [--cpu-limit S] [--memory-gib G] [--scope private|public-feedback|samples]
"""

import argparse
import csv
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import make_scene, mse  # noqa: E402

CANDIDATE_UID = 1000
BELOW_BOUND = -0.1          # mean of ln(MSE / bound) over the scenes: geometric-mean error 10% under the bounds
RUNNER = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
mosaic = np.load(sys.argv[2])
import solution
out = solution.reconstruct(mosaic, float(sys.argv[3]))
np.save(sys.argv[4], np.asarray(out, dtype=np.float64))
'''


def truth_hash(truth: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(truth, dtype=np.float64).tobytes()).hexdigest()


def demote(cpu_limit: int, memory: int):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        os.setgid(CANDIDATE_UID)
        os.setgroups([])
        os.setuid(CANDIDATE_UID)
    return apply


def run_scene(scene: dict, submission: Path, cpu_limit: int, memory: int) -> dict:
    drawn = make_scene(int(scene['seed']))
    if truth_hash(drawn['truth']) != scene['truth_sha256']:
        raise RuntimeError(f'{scene["id"]}: the generated truth does not match its recorded hash')
    work = Path(tempfile.mkdtemp(prefix='scene-'))
    try:
        os.chown(work, CANDIDATE_UID, CANDIDATE_UID)
        np.save(work / 'mosaic.npy', drawn['mosaic'])
        os.chmod(work / 'mosaic.npy', 0o644)
        env = {'HOME': str(work), 'TMPDIR': str(work), 'PATH': '/usr/local/bin:/usr/bin:/bin', 'OMP_NUM_THREADS': '1',
               'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
        start, usage = time.monotonic(), resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            done = subprocess.run([sys.executable, '-I', '-c', RUNNER, str(submission), str(work / 'mosaic.npy'),
                                   repr(drawn['sigma_n']), str(work / 'out.npy')], cwd=work, env=env, capture_output=True,
                                  text=True, timeout=3 * cpu_limit + 30, preexec_fn=demote(cpu_limit, memory))
            code, tail = done.returncode, (done.stderr or '').strip().splitlines()[-1:] or ['']
        except subprocess.TimeoutExpired:
            code, tail = None, ['wall-clock timeout']
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (after.ru_utime - usage.ru_utime) + (after.ru_stime - usage.ru_stime)
        row = {'id': scene['id'], 'wall_s': round(time.monotonic() - start, 3), 'cpu_s': round(cpu, 3),
               'bound_mse': scene['bound_mse'], 'mse': None, 'log_ratio': None}
        if code is None:
            return {**row, 'status': 'timeout', 'reason': tail[0]}
        if code != 0:
            limited = code in (-24, 152) or cpu >= cpu_limit
            return {**row, 'status': 'cpu_limit' if limited else 'crash', 'reason': tail[0][:300]}
        try:
            out = np.load(work / 'out.npy', allow_pickle=False)
        except Exception as error:  # noqa: BLE001 - any unreadable output is an invalid output
            return {**row, 'status': 'invalid_output', 'reason': f'unreadable output: {type(error).__name__}'}
        if out.shape != drawn['truth'].shape or not np.all(np.isfinite(out)):
            return {**row, 'status': 'invalid_output', 'reason': f'output shape {out.shape} or non-finite values'}
        error = mse(out, drawn['truth'])
        ln_ratio = math.log(error / scene['bound_mse']) if error > 0 else float('-inf')
        return {**row, 'status': 'ok', 'reason': '', 'mse': error, 'ln_ratio': ln_ratio, 'log_ratio': max(0.0, ln_ratio)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('submission', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cpu-limit', type=int, default=60)
    parser.add_argument('--memory-gib', type=float, default=4)
    parser.add_argument('--scope', choices=('private', 'public-feedback', 'samples'), default='private')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = json.loads(args.scenes.read_text())
    rows = [run_scene(scene, args.submission, args.cpu_limit, int(args.memory_gib * 2 ** 30)) for scene in scenes]
    with (args.out / 'per_scene.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['dataset', 'scene', 'status', 'reason', 'mean_rmse', 'mse', 'bound_mse', 'wall_s', 'cpu_s'])
        writer.writeheader()
        for r in rows:
            dataset, _, name = r['id'].partition('__')
            writer.writerow({'dataset': dataset, 'scene': r['id'], 'status': r['status'], 'reason': r['reason'],
                             'mean_rmse': r['log_ratio'], 'mse': r['mse'], 'bound_mse': r['bound_mse'],
                             'wall_s': r['wall_s'], 'cpu_s': r['cpu_s']})
    failed = [r for r in rows if r['status'] != 'ok']
    raw = None if failed else sum(r['log_ratio'] for r in rows) / len(rows)
    reason = f'{failed[0]["id"]}: {failed[0]["status"]} {failed[0]["reason"]}'.strip() if failed else None
    # No estimator beats the bound in expectation and a scene's MSE averages 4 x 65536 values, so a submission whose
    # errors sit clearly below the bounds used information the mosaics do not carry: invalid, kept for review.
    unclamped = None if failed else sum(r['ln_ratio'] for r in rows) / len(rows)
    if unclamped is not None and unclamped < BELOW_BOUND:
        failed, raw = rows, None
        reason = f'mean ln(MSE / bound) = {unclamped:.3f} < {BELOW_BOUND}: below the lower bound, held for review'
    summary = {'status': 'ok' if not failed else 'submission_failure', 'scope': args.scope, 'raw_error': raw, 'scenes': len(rows),
               'failures': len(failed), 'reason': reason, 'mean_ln_ratio_unclamped': unclamped,
               'scenes_below_bound': sum(1 for r in rows if r.get('ln_ratio') is not None and r['ln_ratio'] < 0),
               'mse_ratio_geomean': math.exp(raw) if raw is not None else None,
               'max_cpu_s': max((r['cpu_s'] for r in rows), default=None), 'scene_rows': rows}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    (args.out / 'verdict.json').write_text(json.dumps({k: summary[k] for k in ('status', 'raw_error', 'scenes', 'failures', 'reason', 'max_cpu_s')}) + '\n')
    print(json.dumps({k: summary[k] for k in ('status', 'raw_error', 'scenes', 'failures', 'reason')}))


if __name__ == '__main__':
    main()
