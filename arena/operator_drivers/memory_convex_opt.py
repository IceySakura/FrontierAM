"""Interactive OS-enforced memory-bounded sandboxed grader for memory-convex-opt v1.

For each job:
  1. Verifies README.md + solver.py (and runs optional build.sh in an offline container before locking read-only).
  2. Starts one read-only offline container (--read-only, --network none, --tmpfs /dev/shm:ro,size=0, ZERO
     writable paths, 1 CPU, 4 GiB, UID 1000) with our trusted /opt/mco_runner.py mounted read-only.
  3. For each instance, reconstructs the hidden rotated 1-Lipschitz convex function on the host (verifying
     SHA-256), executes python3 -B /opt/mco_runner.py /workspace/submission via docker exec -i (which forks a
     fresh child per step and checks len(state) <= M_bytes to the exact byte), and evaluates F(x_hat) / F(0).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import selectors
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VERSION_NAME = os.environ.get('FRONTIERAM_MCO_VERSION', 'v1')
VERSION = ROOT / 'tasks/memory-convex-opt/versions' / VERSION_NAME
RUNNER_HOST = VERSION / 'workspace/tools/mco_runner.py'
sys.path.insert(0, str(VERSION / 'generation'))
from mco_core import ERROR_CAP, ConvexInstance, aggregate, log10_subopt, score_100  # noqa: E402

MEMORY = 4 * 2**30
UID = 1000
MAX_LINE = 16 * 2**20


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def _dec(b64: str, d: int) -> np.ndarray:
    if not isinstance(b64, str):
        raise ValueError('x_b64 must be a string')
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != 8 * d:
        raise ValueError(f'x byte length {len(raw)} != {8 * d}')
    arr = np.frombuffer(raw, dtype='<f8').copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError('x contains non-finite values')
    nrm = float(np.linalg.norm(arr))
    if nrm > 1.0 + 1e-6:
        raise ValueError(f'||x||_2 = {nrm:.6g} exceeds unit ball')
    if nrm > 1.0:
        arr = arr / nrm
    return arr


class SubmissionError(RuntimeError):
    pass


class OracleFault(RuntimeError):
    pass


@contextmanager
def sandbox(docker_host: str, image: str, cpuset: str, cgroup_parent: str, submission: Path, scratch: Path,
            required: tuple[str, ...] = ('README.md', 'solver.py')):
    """The container and its lifecycle. `required` is the submission contract, which differs by task:
    memory-convex-opt imports solver.py from a trusted runner, weakly-convex-oracle execs run.sh."""
    work = Path(tempfile.mkdtemp(prefix='mco-v1-', dir=scratch))
    work.chmod(0o755)
    copy = work / 'submission'
    shutil.copytree(submission, copy, symlinks=True)

    missing = [name for name in required if not (copy / name).is_file()]
    if missing:
        shutil.rmtree(work, ignore_errors=True)
        raise SubmissionError(f'submission must contain {" and ".join(required)}')

    docker = ['docker', '-H', docker_host]
    if (copy / 'build.sh').is_file():
        for base, dirs, files in os.walk(copy):
            for name in [base, *(os.path.join(base, n) for n in dirs + files)]:
                os.lchown(name, UID, UID)
        bname = f'frontieram-mco-build-{secrets.token_hex(6)}'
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

    # Lock submission read-only and root-owned
    for base, dirs, files in os.walk(copy):
        for name in [base, *(os.path.join(base, n) for n in dirs + files)]:
            os.lchown(name, 0, 0)
            if not os.path.islink(name):
                mode = os.stat(name).st_mode
                os.chmod(name, (mode | 0o444 | (0o111 if mode & 0o111 or os.path.isdir(name) else 0)) & ~0o222)

    # Pure --read-only container with ZERO writable filesystems (even /dev/shm is read-only size 0)
    cname = f'frontieram-mco-v1-{secrets.token_hex(6)}'
    try:
        subprocess.run(
            [*docker, 'run', '-d', '--name', cname, '--network', 'none', '--ipc', 'private',
             '--cpus', '1', '--cpuset-cpus', cpuset, '--cgroup-parent', cgroup_parent,
             '--memory', str(MEMORY), '--memory-swap', str(MEMORY),
             '--pids-limit', '256', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
             '--user', f'{UID}:{UID}', '--log-driver', 'none', '--read-only',
             '--tmpfs', '/dev/shm:ro,nosuid,nodev,noexec,size=0',
             '-e', 'PYTHONDONTWRITEBYTECODE=1',
             '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
             '--mount', f'type=bind,src={copy},dst=/workspace/submission,readonly',
             '--mount', f'type=bind,src={RUNNER_HOST},dst=/opt/mco_runner.py,readonly',
             '--workdir', '/workspace/submission', '--entrypoint', 'sleep', image, 'infinity'],
            check=True, capture_output=True, timeout=120)
        yield docker, cname
    finally:
        subprocess.run([*docker, 'rm', '-f', cname], capture_output=True, timeout=120)
        shutil.rmtree(work, ignore_errors=True)


def reset(docker: list[str], cname: str) -> None:
    subprocess.run([*docker, 'exec', '-u', f'{UID}:{UID}', cname, 'sh', '-c', 'kill -KILL -1 2>/dev/null; true'],
                   capture_output=True, timeout=60)


def _readline_timed(fd: int, leftover: bytes, deadline: float) -> tuple[bytes, bytes]:
    if b'\n' in leftover:
        line, rest = leftover.split(b'\n', 1)
        return line + b'\n', rest
    buf = bytearray(leftover)
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    try:
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError('case wall-clock limit exceeded')
            if not sel.select(timeout=min(rem, 0.2)):
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                return bytes(buf), b''
            nl = chunk.find(b'\n')
            if nl != -1:
                buf.extend(chunk[:nl + 1])
                if len(buf) > MAX_LINE:
                    raise ValueError('protocol line exceeded size limit')
                return bytes(buf), chunk[nl + 1:]
            buf.extend(chunk)
            if len(buf) > MAX_LINE:
                raise ValueError('protocol line exceeded size limit')
    finally:
        sel.close()


def run_instance(docker: list[str], cname: str, spec: dict, case_limit: float) -> dict:
    d, T, M_bytes = int(spec['d']), int(spec['T']), int(spec['M_bytes'])
    try:
        inst = ConvexInstance(spec)
        if 'instance_sha256' in spec and inst.instance_sha256 != spec['instance_sha256']:
            raise OracleFault(f'instance SHA-256 mismatch on {spec["id"]}')
    except OracleFault:
        raise
    except Exception as exc:
        raise OracleFault(f'oracle generation failed on {spec["id"]}: {exc}') from exc

    t0 = time.monotonic()
    deadline = t0 + case_limit
    proc = subprocess.Popen(
        [*docker, 'exec', '-i', '-u', f'{UID}:{UID}', cname, 'python3', '-B', '/opt/mco_runner.py', '/workspace/submission'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    queried = 0
    max_state_bytes = 0
    x_hat: np.ndarray | None = None
    failure: str | None = None
    try:
        assert proc.stdin and proc.stdout
        proc.stdin.write((json.dumps({'op': 'init', 'id': spec['id'], 'd': d, 'T': T, 'M_bytes': M_bytes}) + '\n').encode('ascii'))
        proc.stdin.flush()
        fd = proc.stdout.fileno()
        leftover = b''
        while True:
            raw_line, leftover = _readline_timed(fd, leftover, deadline)
            if not raw_line:
                failure = 'eof_without_result'
                break
            msg = json.loads(raw_line.decode('utf-8'))
            op = msg.get('op')
            sb = int(msg.get('state_bytes', 0))
            if sb > M_bytes:
                failure = f'state_bytes {sb} > M_bytes {M_bytes}'
                break
            if sb > max_state_bytes:
                max_state_bytes = sb
            if op == 'error':
                failure = str(msg.get('error', 'runner_error'))[:200]
                break
            if op == 'query':
                if queried >= T:
                    failure = f'query_budget_exceeded ({queried + 1} > {T})'
                    break
                x_q = _dec(msg.get('x_b64'), d)
                f_val, g_vec = inst.oracle(x_q)
                queried += 1
                rep = json.dumps({'op': 'oracle', 'f': float(f_val), 'g_b64': _enc(g_vec)}) + '\n'
                proc.stdin.write(rep.encode('ascii'))
                proc.stdin.flush()
            elif op == 'result':
                x_hat = _dec(msg.get('x_b64'), d)
                break
            else:
                failure = f'unknown_op:{op}'
                break
    except TimeoutError:
        failure = f'timeout ({case_limit:.1f}s)'
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'[:200]
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    wall = round(time.monotonic() - t0, 3)
    reset(docker, cname)

    if failure is None and x_hat is not None:
        f_hat, _ = inst.oracle(x_hat)
        subopt = log10_subopt(f_hat, inst.f_init)
        return {
            'id': spec['id'], 'family': spec['family'], 'regime': spec['regime'],
            'd': d, 'T': T, 'M_bytes': M_bytes, 'queried': queried, 'max_state_bytes': max_state_bytes,
            'ok': True, 'reason': None, 'wall_s': wall,
            'f_hat': float(f_hat), 'f_init': float(inst.f_init), 'log10_subopt': float(subopt),
        }
    return {
        'id': spec['id'], 'family': spec['family'], 'regime': spec['regime'],
        'd': d, 'T': T, 'M_bytes': M_bytes, 'queried': queried, 'max_state_bytes': max_state_bytes,
        'ok': False, 'reason': failure or 'unknown_failure', 'wall_s': wall,
        'f_hat': None, 'f_init': float(inst.f_init), 'log10_subopt': float(ERROR_CAP),
    }


def main() -> None:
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
        with sandbox(docker_host, args.image, args.cpuset, args.cgroup_parent, args.submission, scratch) as (docker, cname):
            rows = [run_instance(docker, cname, sp, args.case_limit) for sp in cases]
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
    if n_fail > len(rows) / 2:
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
