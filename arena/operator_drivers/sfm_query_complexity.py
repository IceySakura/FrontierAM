"""Interactive sandboxed grading for sfm-query-complexity v1 (black-box value-oracle Submodular Function Minimization).

Each grading job starts one isolated container on the grading slot (--network none, single physical CPU, 4 GiB,
non-root UID 1000, read-only submission mount, --tmpfs /dev/shm:ro,size=0, /tmp & home wiped between instances).
The host process holds the instance specifications, regenerates each submodular oracle deterministically (verifying
its SHA-256 digest against the sealed instance list), answers `eval` and `eval_bits` value-oracle queries over
stdin/stdout while strictly enforcing the per-instance query budget `budget`, validates the candidate's returned
subset `S_hat`, evaluates `f(S_hat)` on the host (uncounted against budget), and computes exact smoothed-log error.

Protocol (versions/v1/workspace/task/problem.md):
  Host -> Candidate:
    {"op": "init", "id": ID, "n": n, "budget": Q, "time_limit_s": S}
  Candidate -> Host:
    {"op": "eval", "sets": [[...], ...]}                      -> {"op": "values", "values": [float, ...]}
    {"op": "eval_bits", "count": B, "bits_b64": base64(...)}  -> {"op": "values", "values": [float, ...]}
    {"op": "result", "subset": [int, ...]}

Scoring:
  Per instance: e_i = smoothed_log_error(f(S_hat), f*, tau=1e-3) in [0, 1].
  Failed instances (timeout, crash, budget exceeded, invalid subset/protocol) receive e_i = ERROR_CAP (1.0);
  if more than half of instances fail (or build/submission structure is invalid), the submission is invalid (0 points).
  Aggregation: equal-weight mean over (family x regime) cells, then equal-weight mean over all 6 families -> raw E.
  Mapping: E >= U -> 0; W <= E < U -> 50*(U - E)/(U - W); E < W -> 100 - 50*E/W (exact f* = 0 -> 100).

Usage: sfm_query_complexity.py INSTANCES SUBMISSION OUT --image ID --cpuset C --cgroup-parent P [--case-limit S]
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import secrets
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION_NAME = os.environ.get('FRONTIERAM_SFM_VERSION', 'v1')
VERSION = ROOT / 'tasks/sfm-query-complexity/versions' / VERSION_NAME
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
from sfm_core import (  # noqa: E402
    ERROR_CAP,
    SFMOracle,
    aggregate,
    score_100,
    sets_to_masks,
    smoothed_log_error,
    subset_to_mask,
    unpack_masks_b64,
)

MEMORY = 4 * 2**30
UID = 1000
MAX_LINE = 128 * 2**20  # 128 MiB max protocol line


class SubmissionError(RuntimeError):
    pass


class OracleFault(RuntimeError):
    pass


@contextmanager
def sandbox(docker_host: str, image: str, cpuset: str, cgroup_parent: str, submission: Path, scratch: Path):
    """One read-only offline sandbox container per grading job; optional build.sh runs once before instance loop."""
    work = Path(tempfile.mkdtemp(prefix='sfm-v1-', dir=scratch))
    work.chmod(0o755)
    copy = work / 'submission'
    shutil.copytree(submission, copy, symlinks=True)

    if not (copy / 'README.md').is_file() or not (copy / 'run.sh').is_file():
        shutil.rmtree(work, ignore_errors=True)
        raise SubmissionError('submission must contain README.md and executable run.sh')

    docker = ['docker', '-H', docker_host]
    if (copy / 'build.sh').is_file():
        for base, dirs, files in os.walk(copy):
            for name in [base, *(os.path.join(base, n) for n in dirs + files)]:
                os.lchown(name, UID, UID)
        bname = f'frontieram-sfm-build-{secrets.token_hex(6)}'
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

    cname = f'frontieram-sfm-v1-{secrets.token_hex(6)}'
    try:
        subprocess.run(
            [*docker, 'run', '-d', '--name', cname, '--network', 'none', '--cpus', '1', '--cpuset-cpus', cpuset,
             '--cgroup-parent', cgroup_parent, '--memory', str(MEMORY), '--memory-swap', str(MEMORY),
             '--pids-limit', '256', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
             '--user', f'{UID}:{UID}', '--log-driver', 'none', '--read-only',
             '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=512m,mode=1777',
             '--tmpfs', '/dev/shm:ro,size=0',
             '--tmpfs', f'/home/worker:rw,exec,nosuid,nodev,size=256m,uid={UID},gid={UID}',
             '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
             '--mount', f'type=bind,src={copy},dst=/workspace/submission,readonly',
             '--workdir', '/workspace/submission', '--entrypoint', 'sleep', image, 'infinity'],
            check=True, capture_output=True, timeout=120)
        yield docker, cname
    finally:
        subprocess.run([*docker, 'rm', '-f', cname], capture_output=True, timeout=120)
        shutil.rmtree(work, ignore_errors=True)


def reset(docker: list[str], cname: str) -> None:
    exec_ = [*docker, 'exec', '-u', f'{UID}:{UID}', cname, 'sh', '-c']
    subprocess.run([*exec_, 'kill -KILL -1 2>/dev/null; true'], capture_output=True, timeout=60)
    subprocess.run([*exec_, 'find /tmp /home/worker -mindepth 1 -delete 2>/dev/null; true'], capture_output=True, timeout=60)


def run_instance(docker: list[str], cname: str, inst: dict, case_limit: float) -> dict:
    iid = str(inst['id'])
    n = int(inst['n'])
    budget = int(inst['budget'])
    f_star = float(inst['f_star'])

    try:
        oracle = SFMOracle(inst)
        if 'instance_sha256' in inst and oracle.instance_sha256 != inst['instance_sha256']:
            raise OracleFault(f'instance SHA-256 mismatch on {iid}')
    except OracleFault:
        raise
    except Exception as exc:
        raise OracleFault(f'oracle generation failed on {iid}: {exc}') from exc

    t0 = time.monotonic()
    deadline = t0 + case_limit
    proc = subprocess.Popen(
        [*docker, 'exec', '-i', '-u', f'{UID}:{UID}', cname, './run.sh'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    queried = 0
    result_mask = None
    failure: str | None = None
    try:
        init_msg = json.dumps({
            'op': 'init', 'id': iid, 'n': n, 'budget': budget, 'time_limit_s': case_limit,
        }) + '\n'
        proc.stdin.write(init_msg.encode('ascii'))
        proc.stdin.flush()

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
            if not isinstance(msg, dict):
                raise ValueError('protocol message must be a JSON object')
            op = msg.get('op')
            if op == 'eval':
                sets = msg.get('sets')
                if not isinstance(sets, list) or len(sets) == 0:
                    raise ValueError('eval requires a non-empty list of sets')
                count = len(sets)
                if queried + count > budget:
                    raise ValueError(f'query budget exceeded: {queried} + {count} > {budget}')
                masks = sets_to_masks(sets, n)
                vals = oracle.eval_batch(masks)
                queried += count
                reply = json.dumps({'op': 'values', 'values': [float(v) for v in vals]}) + '\n'
                proc.stdin.write(reply.encode('ascii'))
                proc.stdin.flush()
            elif op == 'eval_bits':
                count_raw = msg.get('count')
                if isinstance(count_raw, bool) or not isinstance(count_raw, int) or count_raw <= 0:
                    raise ValueError(f'eval_bits count must be positive int, got {count_raw!r}')
                count = int(count_raw)
                if queried + count > budget:
                    raise ValueError(f'query budget exceeded: {queried} + {count} > {budget}')
                bits_b64 = msg.get('bits_b64')
                if not isinstance(bits_b64, str):
                    raise ValueError('eval_bits requires string bits_b64')
                masks = unpack_masks_b64(bits_b64, count, n)
                vals = oracle.eval_batch(masks)
                queried += count
                reply = json.dumps({'op': 'values', 'values': [float(v) for v in vals]}) + '\n'
                proc.stdin.write(reply.encode('ascii'))
                proc.stdin.flush()
            elif op == 'result':
                if 'subset' not in msg:
                    raise ValueError('result message missing required key subset')
                result_mask = subset_to_mask(msg['subset'], n)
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
        reset(docker, cname)

    wall_s = time.monotonic() - t0
    if failure is not None or result_mask is None:
        reason = failure or 'no result returned'
        if stderr_tail:
            reason = f'{reason} | stderr: {stderr_tail}'
        return {
            'id': iid, 'family': inst['family'], 'regime': inst['regime'],
            'n': n, 'budget': budget, 'queried': queried,
            'ok': False, 'reason': reason[:400], 'wall_s': round(wall_s, 3),
            'f_hat': None, 'f_star': f_star, 'subset_size': None,
            'smoothed_log_error': float(ERROR_CAP),
        }

    f_hat = float(oracle.eval_mask(result_mask))
    err = float(smoothed_log_error(f_hat, f_star))
    return {
        'id': iid, 'family': inst['family'], 'regime': inst['regime'],
        'n': n, 'budget': budget, 'queried': queried,
        'ok': True, 'reason': None, 'wall_s': round(wall_s, 3),
        'f_hat': f_hat, 'f_star': f_star, 'subset_size': int(result_mask.sum()),
        'smoothed_log_error': err,
    }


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
    scratch = Path('/data/tmp') if Path('/data/tmp').is_dir() else Path('/tmp')

    try:
        with sandbox(docker_host, args.image, args.cpuset, args.cgroup_parent, args.submission, scratch) as (docker, cname):
            rows = [run_instance(docker, cname, inst, args.case_limit) for inst in instances]
    except SubmissionError as exc:
        summary = {'status': 'submission_failure', 'reason': str(exc), 'raw_error': None,
                   'cases': len(instances), 'failures': len(instances), 'max_wall_s': 0.0, 'families': {}, 'rows': []}
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        return
    except OracleFault as exc:
        summary = {'status': 'infrastructure_failure', 'reason': str(exc), 'raw_error': None,
                   'cases': len(instances), 'failures': 0, 'max_wall_s': 0.0, 'families': {}, 'rows': []}
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        sys.exit(2)

    failures = sum(1 for r in rows if not r['ok'])
    max_wall = max((r['wall_s'] for r in rows), default=0.0)
    agg = aggregate(rows)
    if failures > len(rows) / 2:
        first_err = next((r['reason'] for r in rows if not r['ok']), 'too many failures')
        summary = {'status': 'submission_failure',
                   'reason': f'{failures}/{len(rows)} instances failed (first: {first_err})',
                   'raw_error': None, 'cases': len(rows), 'failures': failures,
                   'max_wall_s': max_wall, 'families': agg['families'], 'rows': rows}
    else:
        summary = {'status': 'ok', 'reason': None, 'raw_error': agg['raw_error'],
                   'families': agg['families'], 'cases': len(rows), 'failures': failures,
                   'max_wall_s': max_wall, 'rows': rows}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
