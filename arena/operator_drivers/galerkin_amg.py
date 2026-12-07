"""Sandboxed grader for galerkin-amg v1/v2/v3 (Strict Galerkin Algebraic Multigrid for SWCDDM & Elliptic PDEs).

For each grading job:
  1. Verifies README.md + run.sh (runs optional build.sh once in an offline container before locking read-only).
  2. Starts one read-only offline container (--network none, 1 CPU, 4 GiB, UID 1000, read-only submission).
  3. For each instance, regenerates the canonical SWCDDM matrix A on the host, verifies CSR SHA-256, writes
     input.npz into an isolated per-case work directory, runs `./run.sh /work/in.npz /work/out.npz` within
     case_limit seconds, and evaluates exact Galerkin coarsening P^T A P, generalized AMLI coarse-grid
     polynomials (v3; backwards-compatible with v1/v2 stationary 1 - (1 - t)^gamma), recursive cycle work
     budget <= gamma_max, symmetry/positivity, and A-reorthogonalized Lanczos condition number kappa(Z A).
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path(__file__).resolve().parents[2]
VERSION_NAME = os.environ.get('FRONTIERAM_AMG_VERSION', 'v1')
VERSION = ROOT / 'tasks/galerkin-amg/versions' / VERSION_NAME
def _generation_dir(version_dir: Path) -> Path:
    """Where this version's generator lives.

    A version that inherits its instances has no generation/ of its own and points at the
    donor through task.json, so follow that rather than assuming the directory is adjacent.
    """
    own = version_dir / 'generation'
    if own.is_dir():
        return own
    spec = json.loads((version_dir / 'task.json').read_text())
    return (version_dir.parents[1] / spec['data']['generator']).resolve().parent


sys.path.insert(0, str(_generation_dir(VERSION)))
from amg_core import (  # noqa: E402
    ERROR_CAP,
    aggregate,
    csr_sha256,
    evaluate_hierarchy,
    generate_instance,
    save_input_npz,
    score_100,
)

MEMORY = 4 * 2**30
UID = 1000


class SubmissionError(RuntimeError):
    pass


class OracleFault(RuntimeError):
    pass


@contextmanager
def sandbox(docker_host: str, image: str, cpuset: str, cgroup_parent: str, submission: Path, scratch: Path):
    work = Path(tempfile.mkdtemp(prefix='amg-v1-', dir=scratch))
    work.chmod(0o755)
    copy = work / 'submission'
    shutil.copytree(submission, copy, symlinks=True)
    io_dir = work / 'io'
    io_dir.mkdir()
    io_dir.chmod(0o777)

    if not (copy / 'README.md').is_file() or not (copy / 'run.sh').is_file():
        shutil.rmtree(work, ignore_errors=True)
        raise SubmissionError('submission must contain README.md and executable run.sh')

    docker = ['docker', '-H', docker_host]
    if (copy / 'build.sh').is_file():
        for base, dirs, files in os.walk(copy):
            for name in [base, *(os.path.join(base, n) for n in dirs + files)]:
                os.lchown(name, UID, UID)
        bname = f'frontieram-amg-build-{secrets.token_hex(6)}'
        try:
            done = subprocess.run(
                [*docker, 'run', '--rm', '--name', bname, '--network', 'none', '--cpus', '1',
                 '--cpuset-cpus', cpuset, '--cgroup-parent', cgroup_parent,
                 '--memory', str(MEMORY), '--memory-swap', str(MEMORY),
                 '--pids-limit', '256', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
                 '--user', f'{UID}:{UID}', '--log-driver', 'none',
                 '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=512m,mode=1777',
                 '--mount', f'type=bind,src={copy},dst=/workspace/submission',
                 '--workdir', '/workspace/submission', image, 'bash', 'build.sh'],
                capture_output=True, text=True, timeout=300)
            if done.returncode != 0:
                tail = (done.stderr or done.stdout).strip()[-300:]
                raise SubmissionError(f'build.sh failed (exit {done.returncode}): {tail}')
        except subprocess.TimeoutExpired:
            subprocess.run([*docker, 'rm', '-f', bname], capture_output=True, timeout=60)
            raise SubmissionError('build.sh timed out (300 s)') from None

    for base, dirs, files in os.walk(copy):
        for name in [base, *(os.path.join(base, n) for n in dirs + files)]:
            os.lchown(name, 0, 0)
            if not os.path.islink(name):
                mode = os.stat(name).st_mode
                os.chmod(name, (mode | 0o444 | (0o111 if mode & 0o111 or os.path.isdir(name) else 0)) & ~0o222)
    run_sh = copy / 'run.sh'
    os.chmod(run_sh, os.stat(run_sh).st_mode | 0o555)

    cname = f'frontieram-amg-v1-{secrets.token_hex(6)}'
    try:
        subprocess.run(
            [*docker, 'run', '-d', '--name', cname, '--network', 'none', '--cpus', '1', '--cpuset-cpus', cpuset,
             '--cgroup-parent', cgroup_parent, '--memory', str(MEMORY), '--memory-swap', str(MEMORY),
             '--pids-limit', '256', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
             '--user', f'{UID}:{UID}', '--log-driver', 'none', '--read-only',
             '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=512m,mode=1777',
             '--tmpfs', f'/home/worker:rw,exec,nosuid,nodev,size=256m,uid={UID},gid={UID}',
             '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
             '--mount', f'type=bind,src={copy},dst=/workspace/submission,readonly',
             '--mount', f'type=bind,src={io_dir},dst=/work',
             '--workdir', '/workspace/submission', '--entrypoint', 'sleep', image, 'infinity'],
            check=True, capture_output=True, timeout=120)
        yield docker, cname, io_dir
    finally:
        subprocess.run([*docker, 'rm', '-f', cname], capture_output=True, timeout=120)
        shutil.rmtree(work, ignore_errors=True)


def reset(docker: list[str], cname: str, io_dir: Path) -> None:
    exec_ = [*docker, 'exec', '-u', f'{UID}:{UID}', cname, 'sh', '-c']
    subprocess.run([*exec_, 'kill -KILL -1 2>/dev/null; true'], capture_output=True, timeout=60)
    subprocess.run([*exec_, 'find /tmp /home/worker -mindepth 1 -delete 2>/dev/null; true'], capture_output=True, timeout=60)
    for p in io_dir.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def run_instance(docker: list[str], cname: str, io_dir: Path, spec: dict, case_limit: float) -> dict:
    iid = spec['id']
    n_coarse_max = int(spec['n_coarse_max'])
    gamma_max = float(spec['gamma_max'])
    try:
        A0 = generate_instance(spec)
        if 'matrix_sha256' in spec and csr_sha256(A0) != spec['matrix_sha256']:
            raise OracleFault(f'CSR SHA-256 mismatch on {iid}')
    except OracleFault:
        raise
    except Exception as exc:
        raise OracleFault(f'matrix generation failed on {iid}: {exc}') from exc

    in_host = io_dir / 'in.npz'
    out_host = io_dir / 'out.npz'
    save_input_npz(in_host, A0, n_coarse_max=n_coarse_max, gamma_max=gamma_max, time_limit_s=case_limit)
    os.chmod(in_host, 0o444)

    t0 = time.monotonic()
    failure: str | None = None
    try:
        done = subprocess.run(
            [*docker, 'exec', '-u', f'{UID}:{UID}', cname, './run.sh', '/work/in.npz', '/work/out.npz'],
            capture_output=True, text=True, timeout=case_limit)
        if done.returncode != 0:
            tail = (done.stderr or done.stdout).strip().splitlines()
            failure = f'exit {done.returncode}: {tail[-1][:160] if tail else ""}'
        elif not out_host.is_file():
            failure = 'output.npz not written'
    except subprocess.TimeoutExpired:
        failure = f'timeout ({case_limit:.1f}s)'
    wall = round(time.monotonic() - t0, 3)

    if failure is None:
        ev = evaluate_hierarchy(A0, out_host, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
        row = {
            'id': iid, 'family': spec['family'], 'regime': spec['regime'],
            'n': int(A0.shape[0]), 'nnz': int(A0.nnz),
            'n_coarse_max': n_coarse_max, 'gamma_max': gamma_max,
            'wall_s': wall, **ev,
        }
    else:
        row = {
            'id': iid, 'family': spec['family'], 'regime': spec['regime'],
            'n': int(A0.shape[0]), 'nnz': int(A0.nnz),
            'n_coarse_max': n_coarse_max, 'gamma_max': gamma_max,
            'wall_s': wall, 'ok': False, 'reason': failure,
            'lmin': None, 'lmax': None, 'kappa': None, 'log10_kappa': float(ERROR_CAP),
            'cycle_complexity': None, 'op_complexity': None, 'work_units': None,
            'num_levels': None, 'n_coarse': None,
        }

    reset(docker, cname, io_dir)
    return row


def run_self_test() -> None:
    """Verify v3 generalized AMLI evaluator validates v2-style hierarchies identically to v2."""
    import importlib.util

    def _load(name: str, path: Path):
        sp = importlib.util.spec_from_file_location(name, str(path))
        assert sp and sp.loader
        mod = importlib.util.module_from_spec(sp)
        sys.modules[name] = mod
        sp.loader.exec_module(mod)
        return mod

    v2_core = _load('_selftest_amg_v2', ROOT / 'tasks/galerkin-amg/versions/v2/generation/amg_core.py')
    v3_core = _load('_selftest_amg_v3', ROOT / 'tasks/galerkin-amg/versions/v3/generation/amg_core.py')
    res = v3_core.self_test_v2_compatibility()

    # Cross-check a real v2 weak-reference hierarchy (V-cycle gamma=1 and W-cycle gamma=2) between v2 and v3
    sys.path.insert(0, str(ROOT / 'tasks/galerkin-amg/references/r1/weak'))
    import solve as weak_solve  # noqa: E402

    A0 = v2_core.gen_aniso_swirl_2d(seed=101, m=40, eps=1e-4)
    P_list, meta_v = weak_solve.build_hierarchy(A0, 24, 14.0)

    def _pack(Ps, ms):
        d = {'num_levels': np.int64(len(Ps)), 'meta_json': np.array(json.dumps({'levels': ms}))}
        for lv, P in enumerate(Ps):
            d[f'P_{lv}_data'] = P.data
            d[f'P_{lv}_indices'] = P.indices
            d[f'P_{lv}_indptr'] = P.indptr
            d[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)
        return d

    import numpy as np  # noqa: E402

    ev2_v = v2_core.evaluate_hierarchy(A0, _pack(P_list, meta_v), n_coarse_max=24, gamma_max=14.0)
    ev3_v = v3_core.evaluate_hierarchy(A0, _pack(P_list, meta_v), n_coarse_max=24, gamma_max=14.0)
    assert ev2_v['ok'] and ev3_v['ok']
    assert ev2_v['kappa'] == ev3_v['kappa'] and ev2_v['cycle_complexity'] == ev3_v['cycle_complexity']

    meta_w = [{'smoother': 'ssor', 'nu': 1, 'omega': 1.15, 'gamma': 2} for _ in P_list]
    ev2_w = v2_core.evaluate_hierarchy(A0, _pack(P_list, meta_w), n_coarse_max=24, gamma_max=14.0)
    ev3_w = v3_core.evaluate_hierarchy(A0, _pack(P_list, meta_w), n_coarse_max=24, gamma_max=14.0)
    assert ev2_w['ok'] and ev3_w['ok']
    assert ev2_w['kappa'] == ev3_w['kappa'] and ev2_w['cycle_complexity'] == ev3_w['cycle_complexity']

    print(json.dumps({
        'status': 'ok',
        'v3_self_test': res,
        'v2_vs_v3_vcycle_kappa': ev3_v['kappa'],
        'v2_vs_v3_wcycle_kappa': ev3_w['kappa'],
        'exact_match': True,
    }, indent=2))


def main() -> None:
    if '--self-test' in sys.argv[1:]:
        run_self_test()
        return

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cases_json', type=Path)
    ap.add_argument('submission', type=Path)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--image', required=True)
    ap.add_argument('--cpuset', required=True)
    ap.add_argument('--cgroup-parent', required=True)
    ap.add_argument('--case-limit', type=float, default=30.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(args.cases_json.read_text())
    cases = raw['instances'] if isinstance(raw, dict) else raw
    docker_host = os.environ.get('DOCKER_HOST', 'unix:///var/run/docker.sock')
    scratch = Path('/data/tmp') if Path('/data/tmp').is_dir() else Path('/tmp')

    try:
        with sandbox(docker_host, args.image, args.cpuset, args.cgroup_parent, args.submission, scratch) as (docker, cname, io_dir):
            rows = [run_instance(docker, cname, io_dir, sp, args.case_limit) for sp in cases]
    except SubmissionError as exc:
        summary = {'status': 'submission_failure', 'reason': str(exc), 'raw_error': None,
                   'cases': len(cases), 'failures': len(cases), 'max_wall_s': 0.0, 'families': {}, 'rows': []}
        (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        return
    except OracleFault as exc:
        summary = {'status': 'infrastructure_failure', 'reason': str(exc), 'raw_error': None,
                   'cases': len(cases), 'failures': len(cases), 'max_wall_s': 0.0, 'families': {}, 'rows': []}
        (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        sys.exit(2)

    n_fail = sum(not r['ok'] for r in rows)
    agg = aggregate(rows)
    max_wall = max((r['wall_s'] for r in rows), default=0.0)
    max_fail_allowed = len(rows) / 4 if VERSION_NAME == 'v3' else len(rows) / 2
    if n_fail > max_fail_allowed:
        summary = {'status': 'submission_failure', 'reason': f'too many failed instances ({n_fail}/{len(rows)})',
                   'raw_error': agg['raw_error'], 'cases': len(rows), 'failures': n_fail,
                   'max_wall_s': max_wall, 'families': agg['families'], 'rows': rows}
    else:
        summary = {'status': 'ok', 'reason': None, 'raw_error': agg['raw_error'],
                   'cases': len(rows), 'failures': n_fail, 'max_wall_s': max_wall,
                   'families': agg['families'], 'rows': rows}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
