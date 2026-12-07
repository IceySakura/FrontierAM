"""Interactive sandboxed grading for hss-approximation v1 (black-box matvec HSS approximation).

Each grading job starts one isolated container on the grading slot (--network none, single physical CPU, 4 GiB,
non-root UID 1000, read-only submission mount, /tmp & home wiped between instances). The host process holds the
instance specifications, regenerates each matrix A deterministically (verifying its SHA-256 digest against the
sealed instance list), answers matvec / rmatvec queries over stdin/stdout while enforcing the exact query budget,
validates and reconstructs the candidate's telescoping HSS factors B in HSS(L, k), and computes exact ||A - B||_F^2.

Protocol (versions/v1/workspace/task/problem.md):
  Host -> Candidate:
    {"op": "init", "id": ID, "N": N, "L": L, "k": k, "budget": Q, "time_limit_s": S}
  Candidate -> Host:
    {"op": "matvec" | "rmatvec", "cols": s, "data_b64": base64(float64[N, s])} -> {"op": "values", "data_b64": ...}
    {"op": "result", "D0": b64, "U": [b64...], "V": [b64...], "D": [b64...]}

Scoring:
  Per instance: e_i = min(log10(max(||A - B||_F^2 / lb_frob2, 1.0)), ERROR_CAP=3.0).
  Failed instances (timeout, crash, budget exceeded, invalid HSS output) receive e_i = ERROR_CAP (3.0);
  if more than half of instances fail (or build/submission structure is invalid), the submission is invalid (0 points).
  Aggregation: equal-weight mean over (family x regime) cells, then equal-weight mean over all 6 families -> raw E.
  Mapping: E >= U -> 0; W <= E < U -> 50*(U - E)/(U - W); E < W -> 100 - 50*E/W (LB=0 -> 100).

Usage: hss_approximation.py INSTANCES SUBMISSION OUT --image ID --cpuset C --cgroup-parent P [--case-limit S]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
# Pinned, not setdefault: the manifest's matrix_sha256 is a function of the BLAS thread count
# as well as the LAPACK build, so an ambient OPENBLAS_NUM_THREADS=8 would fault every family
# that goes through a dense factorisation. Measured: one sample instance hashes 629bdb1e at one
# thread and 824c3ed2 at eight, same interpreter.
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import secrets
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VERSION_NAME = os.environ.get('FRONTIERAM_HSS_VERSION', 'v1')
VERSION = ROOT / 'tasks/hss-approximation/versions' / VERSION_NAME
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
from hss_core import ERROR_CAP, HSSFactors, expand_hss, log10_excess, make_matrix  # noqa: E402

MEMORY = 4 * 2**30
UID = 1000
MAX_LINE = 128 * 2**20  # 128 MiB max protocol line (plenty for N=2048 batches & HSS factors)


def _decode(b64: str, shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(b64, str):
        raise ValueError('data_b64 must be a base64 string')
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    expected = int(np.prod(shape)) * 8
    if len(raw) != expected:
        raise ValueError(f'array byte length {len(raw)} != expected {expected} for shape {shape}')
    arr = np.frombuffer(raw, dtype='<f8').reshape(shape).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError('array contains non-finite values')
    return arr


def _encode(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


@contextmanager
def sandbox(docker_host: str, image: str, cpuset: str, cgroup_parent: str, submission: Path, scratch: Path):
    """One read-only sandbox container per grading job; optional build.sh runs once before instance loop."""
    work = Path(tempfile.mkdtemp(prefix='hss-v1-', dir=scratch))
    work.chmod(0o755)
    copy = work / 'submission'
    shutil.copytree(submission, copy, symlinks=True)

    # Check required files
    if not (copy / 'README.md').is_file() or not (copy / 'run.sh').is_file():
        shutil.rmtree(work, ignore_errors=True)
        raise SubmissionError('submission must contain README.md and executable run.sh')

    docker = ['docker', '-H', docker_host]
    # Run optional build.sh in an isolated offline container (writable copy) before locking submission read-only
    if (copy / 'build.sh').is_file():
        for base, dirs, files in os.walk(copy):
            for name in [base, *(os.path.join(base, n) for n in dirs + files)]:
                os.lchown(name, UID, UID)
        bname = f'frontieram-hss-build-{secrets.token_hex(6)}'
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
    run_sh = copy / 'run.sh'
    os.chmod(run_sh, os.stat(run_sh).st_mode | 0o555)

    name = f'frontieram-hss-v1-{secrets.token_hex(6)}'
    try:
        subprocess.run(
            [*docker, 'run', '-d', '--name', name, '--network', 'none', '--cpus', '1', '--cpuset-cpus', cpuset,
             '--cgroup-parent', cgroup_parent, '--memory', str(MEMORY), '--memory-swap', str(MEMORY),
             '--pids-limit', '256', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
             '--user', f'{UID}:{UID}', '--log-driver', 'none', '--read-only',
             '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=512m,mode=1777',
             '--tmpfs', f'/home/worker:rw,exec,nosuid,nodev,size=256m,uid={UID},gid={UID}',
             '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
             '--mount', f'type=bind,src={copy},dst=/workspace/submission,readonly',
             '--workdir', '/workspace/submission', '--entrypoint', 'sleep', image, 'infinity'],
            check=True, capture_output=True, timeout=120)
        yield docker, name
    finally:
        subprocess.run([*docker, 'rm', '-f', name], capture_output=True, timeout=120)
        shutil.rmtree(work, ignore_errors=True)


def reset(docker: list[str], name: str) -> None:
    exec_ = [*docker, 'exec', '-u', f'{UID}:{UID}', name, 'sh', '-c']
    subprocess.run([*exec_, 'kill -KILL -1 2>/dev/null; true'], capture_output=True, timeout=60)
    subprocess.run([*exec_, 'find /tmp /home/worker -mindepth 1 -delete 2>/dev/null; true'], capture_output=True, timeout=60)


class SubmissionError(RuntimeError):
    pass


class OracleFault(RuntimeError):
    pass


def _readline_timed(stream, deadline: float, max_bytes: int) -> bytes:
    """Read one newline-terminated line before deadline, capping memory at max_bytes."""
    sel = selectors.DefaultSelector()
    sel.register(stream, selectors.EVENT_READ)
    buf = bytearray()
    fd = stream.fileno()
    try:
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError('case wall-clock limit exceeded')
            if not sel.select(timeout=min(rem, 0.2)):
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                return bytes(buf)
            nl = chunk.find(b'\n')
            if nl != -1:
                buf.extend(chunk[:nl + 1])
                if len(buf) > max_bytes:
                    raise ValueError('protocol line exceeded size limit')
                # Note: candidate should wait for our reply before sending next line; leftover bytes shouldn't exist
                return bytes(buf)
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError('protocol line exceeded size limit')
    finally:
        sel.close()


def _parse_factors(msg: dict, L: int, k: int) -> HSSFactors:
    D0 = _decode(msg.get('D0'), (2 * k, 2 * k))
    U_raw, V_raw, D_raw = msg.get('U'), msg.get('V'), msg.get('D')
    if not (isinstance(U_raw, list) and isinstance(V_raw, list) and isinstance(D_raw, list)):
        raise ValueError('result U, V, D must be lists of length L')
    if len(U_raw) != L or len(V_raw) != L or len(D_raw) != L:
        raise ValueError(f'result U, V, D must have length L={L}')
    U_map, V_map, D_map = {}, {}, {}
    for idx in range(L):
        ell = idx + 1
        nb = 1 << ell
        U_map[ell] = _decode(U_raw[idx], (nb, 2 * k, k))
        V_map[ell] = _decode(V_raw[idx], (nb, 2 * k, k))
        D_map[ell] = _decode(D_raw[idx], (nb, 2 * k, 2 * k))
    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


def run_instance(docker: list[str], name: str, inst: dict, case_limit: float) -> dict:
    L, k, N, budget = int(inst['L']), int(inst['k']), int(inst['N']), int(inst['budget'])
    lb = float(inst['lb_frob2'])

    # Regenerate exact A on host and verify SHA-256.
    #
    # Four of the six families route through dense factorisations, so their last bits follow
    # the host's NumPy/LAPACK build. The manifest therefore records the runtime it was written
    # under and must be regenerated, by tasks/hss-approximation/versions/v5/generation/rehash.py,
    # whenever that runtime changes. Do not relax this comparison: the generators normalise
    # every instance to ||A||_F^2 = N, so norm-based fallbacks accept a different family's
    # matrix and check nothing.
    try:
        A = make_matrix(inst)
        if 'matrix_sha256' in inst:
            got = hashlib.sha256(np.ascontiguousarray(A, dtype='<f8').tobytes()).hexdigest()
            if got != inst['matrix_sha256']:
                raise OracleFault(
                    f'matrix SHA-256 mismatch on {inst["id"]}: manifest written under NumPy '
                    f'{inst.get("gen_numpy", "unrecorded")}, this host runs {np.__version__}. '
                    f'Confirm the generator is unchanged, then rerun rehash.py on this host.')
    except OracleFault:
        raise
    except Exception as exc:
        raise OracleFault(f'oracle matrix generation failed on {inst["id"]}: {exc}') from exc

    t0 = time.monotonic()
    deadline = t0 + case_limit
    proc = subprocess.Popen(
        [*docker, 'exec', '-i', '-u', f'{UID}:{UID}', name, './run.sh'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    queried = 0
    result_factors: HSSFactors | None = None
    failure: str | None = None
    try:
        init_msg = json.dumps({
            'op': 'init', 'id': inst['id'], 'N': N, 'L': L, 'k': k,
            'budget': budget, 'time_limit_s': case_limit,
        }) + '\n'
        proc.stdin.write(init_msg.encode('ascii'))
        proc.stdin.flush()

        # Use buffered reader over proc.stdout? No, os.read with selector works cleanly because protocol is lock-step
        # Wait: make sure we handle multiple lines if candidate buffers before waiting (unlikely, lockstep)
        leftover = b''
        while True:
            if b'\n' in leftover:
                line, leftover = leftover.split(b'\n', 1)
            else:
                sel = selectors.DefaultSelector()
                sel.register(proc.stdout, selectors.EVENT_READ)
                buf = bytearray(leftover)
                leftover = b''
                fd = proc.stdout.fileno()
                try:
                    while True:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError(f'wall limit {case_limit:.1f}s exceeded')
                        if not sel.select(timeout=min(rem, 0.2)):
                            continue
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            line = bytes(buf)
                            break
                        nl = chunk.find(b'\n')
                        if nl != -1:
                            buf.extend(chunk[:nl])
                            leftover = chunk[nl + 1:]
                            line = bytes(buf)
                            break
                        buf.extend(chunk)
                        if len(buf) > MAX_LINE:
                            raise ValueError('protocol message exceeded 128 MiB')
                finally:
                    sel.close()

            if not line.strip():
                if proc.poll() is not None:
                    raise ValueError('candidate exited without sending result')
                continue

            msg = json.loads(line.decode('ascii'))
            op = msg.get('op')
            if op in ('matvec', 'rmatvec'):
                cols = int(msg.get('cols', 0))
                if cols <= 0 or queried + cols > budget:
                    raise ValueError(f'matvec budget exceeded: {queried} + {cols} > {budget}')
                X = _decode(msg.get('data_b64'), (N, cols))
                Y = (A @ X) if op == 'matvec' else (A.T @ X)
                queried += cols
                reply = json.dumps({'op': 'values', 'data_b64': _encode(Y)}) + '\n'
                proc.stdin.write(reply.encode('ascii'))
                proc.stdin.flush()
            elif op == 'result':
                result_factors = _parse_factors(msg, L, k)
                break
            else:
                raise ValueError(f'unknown op {op!r}')

        proc.stdin.close()
        rem = max(0.5, deadline - time.monotonic())
        try:
            proc.wait(timeout=min(rem, 5.0))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    except TimeoutError as exc:
        failure = str(exc)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError, BrokenPipeError) as exc:
        failure = f'protocol/output error: {exc}'
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        stderr_tail = ''
        try:
            stderr_tail = proc.stderr.read(4096).decode('utf-8', 'replace').strip()[-300:]
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe and not pipe.closed:
                    pipe.close()
            except Exception:
                pass
        reset(docker, name)

    wall_s = time.monotonic() - t0
    if failure is not None or result_factors is None:
        reason = failure or 'no result returned'
        if stderr_tail:
            reason = f'{reason} | stderr: {stderr_tail}'
        return {
            'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'],
            'L': L, 'k': k, 'N': N, 'budget': budget, 'queried': queried,
            'ok': False, 'reason': reason[:400], 'wall_s': round(wall_s, 3),
            'err_frob2': None, 'lb_frob2': lb, 'log10_excess': ERROR_CAP,
        }

    B = expand_hss(result_factors)
    err_frob2 = float(np.sum((A - B) ** 2))
    le = log10_excess(err_frob2, lb, cap=ERROR_CAP)
    return {
        'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'],
        'L': L, 'k': k, 'N': N, 'budget': budget, 'queried': queried,
        'ok': True, 'reason': None, 'wall_s': round(wall_s, 3),
        'err_frob2': err_frob2, 'lb_frob2': lb, 'log10_excess': le,
    }


def aggregate(rows: list[dict]) -> dict:
    """Equal-weight mean per (family, regime) cell, then equal-weight mean per family, then over families."""
    by_fam_reg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam_reg[r['family']][r['regime']].append(float(r['log10_excess']))
    families = {}
    for fam, regs in sorted(by_fam_reg.items()):
        reg_means = {reg: float(np.mean(vals)) for reg, vals in sorted(regs.items())}
        families[fam] = {
            'mean_log10_excess': float(np.mean(list(reg_means.values()))),
            'regimes': reg_means,
        }
    overall = float(np.mean([f['mean_log10_excess'] for f in families.values()])) if families else ERROR_CAP
    return {'raw_error': overall, 'families': families}


def score_100(raw_error: float, weak_error: float, strong_error: float) -> float:
    """Standard FrontierAM 0-100 piecewise-linear mapping: weak U -> 0, strong W -> 50, exact LB (0) -> 100."""
    if raw_error >= weak_error:
        return 0.0
    if raw_error >= strong_error:
        return 50.0 * (weak_error - raw_error) / max(weak_error - strong_error, 1e-12)
    return 100.0 - 50.0 * (raw_error / max(strong_error, 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('instances', type=Path)
    parser.add_argument('submission', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--image', required=True)
    parser.add_argument('--cpuset', required=True)
    parser.add_argument('--cgroup-parent', required=True)
    parser.add_argument('--case-limit', type=float, default=30.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    raw_in = json.loads(args.instances.read_text())
    instances = raw_in['instances'] if isinstance(raw_in, dict) else raw_in
    docker_host = os.environ.get('DOCKER_HOST', 'unix:///var/run/docker.sock')
    scratch = Path(os.environ.get('FRONTIERAM_SCRATCH', '/tmp'))

    try:
        with sandbox(docker_host, args.image, args.cpuset, args.cgroup_parent, args.submission, scratch) as (docker, name):
            rows = [run_instance(docker, name, inst, args.case_limit) for inst in instances]
    except SubmissionError as exc:
        summary = {'status': 'submission_failure', 'reason': str(exc), 'raw_error': None,
                   'cases': len(instances), 'failures': len(instances), 'rows': []}
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        return
    except OracleFault as exc:
        summary = {'status': 'infrastructure_failure', 'reason': str(exc), 'raw_error': None,
                   'cases': len(instances), 'failures': 0, 'rows': []}
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        sys.exit(2)

    failures = sum(1 for r in rows if not r['ok'])
    max_wall = max((r['wall_s'] for r in rows), default=0.0)
    agg = aggregate(rows)
    too_many = (failures * 4 > len(rows)) if VERSION_NAME == 'v5' else (failures > len(rows) // 2)
    if too_many:
        first_err = next((r['reason'] for r in rows if not r['ok']), 'too many failures')
        summary = {'status': 'submission_failure',
                   'reason': f'{failures}/{len(rows)} instances failed (first: {first_err})',
                   'raw_error': None, 'cases': len(rows), 'failures': failures,
                   'max_wall_s': max_wall, 'rows': rows}
    else:
        summary = {'status': 'ok', 'reason': None, 'raw_error': agg['raw_error'],
                   'families': agg['families'], 'cases': len(rows), 'failures': failures,
                   'max_wall_s': max_wall, 'rows': rows}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
