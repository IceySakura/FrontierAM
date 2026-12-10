"""Grade exact black-box SFM by queries spent before the submission sends done.

The v5 sandbox and frozen instance generator are unchanged. The host checks a
single final subset for free; no certificate, retry, or failure-rate cliff.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from arena.operator_drivers.sfm_query_complexity import (  # noqa: E402
    MAX_LINE,
    UID,
    OracleFault,
    SubmissionError,
    reset,
    sandbox,
)

core = import_module('tasks.sfm-query-complexity.versions.v4.generation.sfm_core')
ERROR_CAP = 1.0
QUERY_LIMIT_MULT = 64
EXACT_ABS_TOL = 1e-12  # Numerical equality, as in the r5 calibration probe.
score_100 = core.score_100


def query_limit(n: int) -> int:
    return QUERY_LIMIT_MULT * n


def is_exact(f_hat: float, f_star: float) -> bool:
    return math.isclose(f_hat, f_star, rel_tol=0.0, abs_tol=EXACT_ABS_TOL)


def aggregate(rows: list[dict]) -> dict:
    # The donor aggregate accepts `error` as well as `smoothed_log_error`.
    out = core.aggregate(rows)
    for family in out['families'].values():
        family['mean_query_error'] = family.pop('mean_smoothed_log_error')
    return out


def read_messages(stream, deadline: float, case_limit: float):
    """Read JSON lines under one wall deadline, including partial lines."""
    fd = stream.fileno()
    buf = bytearray()
    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_READ)
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f'wall limit {case_limit:.1f}s exceeded')
            nl = buf.find(b'\n')
            if nl >= 0:
                if nl > MAX_LINE:
                    raise ValueError('protocol message exceeded 128 MiB')
                line = bytes(buf[:nl])
                del buf[:nl + 1]
                if line.strip():
                    msg = json.loads(line.decode('ascii'))
                    if not isinstance(msg, dict):
                        raise ValueError('protocol message must be a JSON object')
                    yield msg
            elif len(buf) > MAX_LINE:
                raise ValueError('protocol message exceeded 128 MiB')
            elif sel.select(timeout=rem):
                chunk = os.read(fd, 65536)
                if not chunk:
                    return
                buf.extend(chunk)


def send_message(fd: int, msg: dict, deadline: float, case_limit: float) -> None:
    """A large oracle reply must not outlive the deadline if the candidate stops reading."""
    data = memoryview((json.dumps(msg) + '\n').encode('ascii'))
    while data:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f'wall limit {case_limit:.1f}s exceeded')
        try:
            data = data[os.write(fd, data):]
        except BlockingIOError:
            with selectors.DefaultSelector() as sel:
                sel.register(fd, selectors.EVENT_WRITE)
                sel.select(timeout=rem)


def run_instance(docker: list[str], cname: str, inst: dict, case_limit: float) -> dict:
    iid, n = str(inst['id']), int(inst['n'])
    t_max = query_limit(n)
    f_star = float(inst['f_star'])
    try:
        oracle = core.SFMOracle(inst)
        if 'instance_sha256' in inst and oracle.instance_sha256 != inst['instance_sha256']:
            raise OracleFault(f'instance SHA-256 mismatch on {iid}')
    except OracleFault:
        raise
    except Exception as exc:
        raise OracleFault(f'oracle generation failed on {iid}: {exc}') from exc

    start = time.monotonic()
    deadline = start + case_limit
    proc = subprocess.Popen(
        [*docker, 'exec', '-i', '-u', f'{UID}:{UID}', cname, './run.sh'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    queried, result_mask, failure = 0, None, None
    try:
        stdin_fd = proc.stdin.fileno()
        os.set_blocking(stdin_fd, False)
        send_message(stdin_fd, {'op': 'init', 'id': iid, 'n': n, 't_max': t_max, 'time_limit_s': case_limit},
                     deadline, case_limit)
        messages = read_messages(proc.stdout, deadline, case_limit)
        try:
            for msg in messages:
                op = msg.get('op')
                if op == 'done':
                    result_mask = core.subset_to_mask(msg['subset'], n)
                    break
                if op == 'eval':
                    sets = msg.get('sets')
                    if not isinstance(sets, list) or not sets:
                        raise ValueError('eval requires a non-empty list of sets')
                    count = len(sets)
                elif op == 'eval_bits':
                    count = msg.get('count')
                    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                        raise ValueError(f'eval_bits count must be positive int, got {count!r}')
                    if not isinstance(msg.get('bits_b64'), str):
                        raise ValueError('eval_bits requires string bits_b64')
                else:
                    raise ValueError(f'unknown op {op!r}')
                if queried + count > t_max:
                    raise ValueError(f'query limit exceeded: {queried} + {count} > {t_max}')
                masks = (core.sets_to_masks(sets, n) if op == 'eval'
                         else core.unpack_masks_b64(msg['bits_b64'], count, n))
                vals = oracle.eval_batch(masks)
                queried += count
                send_message(stdin_fd, {'op': 'values', 'values': [float(v) for v in vals]}, deadline, case_limit)
        finally:
            messages.close()

        proc.stdin.close()
        if result_mask is None:
            raise ValueError('candidate exited without sending done')
        try:
            exit_code = proc.wait(timeout=min(5, max(0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            raise TimeoutError('wall limit exceeded waiting for candidate exit after done') from None
        if exit_code:
            raise ValueError(f'candidate exited with status {exit_code} after done')
    except TimeoutError as exc:
        failure = str(exc)
    except (ValueError, KeyError, TypeError, BrokenPipeError) as exc:
        failure = f'protocol/output error: {exc}'
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        stderr_tail = proc.stderr.read(4096).decode('utf-8', 'replace').strip()[-300:]
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if not pipe.closed:
                pipe.close()
        reset(docker, cname)

    wall_s = time.monotonic() - start
    f_hat = None
    if failure is None:
        f_hat = float(oracle.eval_mask(result_mask))
        if not is_exact(f_hat, f_star):
            failure = 'submitted subset is not an exact minimizer'
    if failure and stderr_tail:
        failure = f'{failure} | stderr: {stderr_tail}'
    queries_used = queried if failure is None else t_max
    return {
        'id': iid, 'family': inst['family'], 'regime': inst['regime'],
        'n': n, 't_max': t_max, 'queried': queried, 'queries_used': queries_used,
        'ok': failure is None, 'reason': failure[:400] if failure else None, 'wall_s': round(wall_s, 3),
        'f_hat': f_hat, 'f_star': f_star, 'subset_size': int(result_mask.sum()) if f_hat is not None else None,
        'error': queries_used / t_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
    except (SubmissionError, OracleFault) as exc:
        invalid = isinstance(exc, SubmissionError)
        summary = {'status': 'submission_failure' if invalid else 'infrastructure_failure',
                   'reason': str(exc), 'raw_error': None, 'cases': len(instances),
                   'failures': len(instances) if invalid else 0, 'max_wall_s': 0.0, 'families': {}, 'rows': []}
    else:
        summary = {'status': 'ok', 'reason': None, **aggregate(rows), 'cases': len(rows),
                   'failures': sum(not r['ok'] for r in rows),
                   'max_wall_s': max((r['wall_s'] for r in rows), default=0.0), 'rows': rows}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    if summary['status'] == 'infrastructure_failure':
        sys.exit(2)


if __name__ == '__main__':
    main()
