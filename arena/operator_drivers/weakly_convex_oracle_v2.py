"""weakly-convex-oracle v2 (hardened instances): how small can ||grad f_{1/(2 rho)}(x_hat)|| get within T oracle calls.

The scored quantity is the paper's own (arXiv:2608.03246v1): on the class F(G, rho, Delta) of rho-weakly
convex, G-Lipschitz functions with f(0) - inf f <= Delta, a point is eps-stationary when the Moreau envelope
gradient ||grad f_{1/(2 rho)}(x)|| = 2 rho ||x - prox(x)|| is at most eps. The resource is the number of
oracle calls; one call returns (f(x), g) with g in the Clarke subdifferential.

Protocol, JSON lines on the submission's stdin/stdout, one fresh ./run.sh per instance:

    driver -> {"op":"init", "id":..., "d":..., "T":..., "rho":..., "G":..., "Delta":..., "m":..., "L":..., "seed":...}
    sub    -> {"op":"query", "x_b64":...}          (at most T times; the T+1-st fails the instance)
    driver -> {"op":"oracle", "f":..., "g_b64":...}
    sub    -> {"op":"result", "x_b64":...}

Unlike memory-convex-opt there is no memory cap and so no trusted fork-per-step runner: the only thing being
metered is the call count, and the driver meters it. The submission may keep whatever state it likes.

The measurement is well posed because f is rho-weakly convex, which makes z -> f(z) + rho||x - z||^2
rho-strongly convex with a unique minimiser; tasks/weakly-convex-oracle/.../check_core.py verifies the solver
against SLSQP to 1e-10.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time

from pathlib import Path

import numpy as np

# The grader runs this file as a standalone script, so the package-relative import is not always
# available; arena.operator_tasks also imports aggregate and score_100 from here as a module. Both
# paths have to work, and the sandbox is shared with memory-convex-opt rather than copied.
try:
    from .memory_convex_opt import OracleFault, SubmissionError, UID, _readline_timed, reset, sandbox
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_convex_opt import OracleFault, SubmissionError, UID, _readline_timed, reset, sandbox

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tasks/weakly-convex-oracle/versions/v2/generation'))
from wco_core import WeaklyConvexMax, moreau  # noqa: E402

# A failed instance takes the per-case error cap and that is the whole penalty (two-axis standard): the
# worst any point can do is ||grad f_{1/(2 rho)}|| = G, so the cap is the error at the starting point.
ERROR_CAP = 3.0


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def _dec(b64: str, d: int) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != 8 * d:
        raise ValueError(f'expected {d} float64 values, got {len(raw) / 8}')
    arr = np.frombuffer(raw, dtype='<f8').copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError('x contains non-finite values')
    return arr


def instance(spec: dict) -> WeaklyConvexMax:
    return WeaklyConvexMax(np.asarray(spec['a']), np.asarray(spec['b']), np.asarray(spec['v']),
                           np.asarray(spec['s']), float(spec['rho']), float(spec['gamma']))


def error(grad_norm: float, initial: float) -> float:
    """log10 of the shrinkage in the Moreau gradient, clipped to [0, ERROR_CAP].

    0 means the submission drove it down by 10^ERROR_CAP or better, ERROR_CAP means it did no better than
    the point it started from. Reporting the shrinkage rather than the raw norm is what makes instances with
    different G comparable; the raw norms are in the row for anyone who wants them.
    """
    if not np.isfinite(grad_norm):
        return ERROR_CAP
    return float(min(ERROR_CAP, max(0.0, np.log10(max(grad_norm, 1e-15) / max(initial, 1e-15)) + ERROR_CAP)))


def run_instance(docker: list[str], cname: str, spec: dict, case_limit: float) -> dict:
    d, T = int(spec['d']), int(spec['T'])
    try:
        f = instance(spec)
        initial = float(spec['grad_norm_at_origin'])
    except Exception as exc:
        raise OracleFault(f'instance build failed on {spec["id"]}: {exc}') from exc

    t0 = time.monotonic()
    deadline = t0 + case_limit
    proc = subprocess.Popen(
        [*docker, 'exec', '-i', '-u', f'{UID}:{UID}', '-w', '/workspace/submission', cname, './run.sh'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    queried, x_hat, failure = 0, None, None
    try:
        assert proc.stdin and proc.stdout
        head = {'op': 'init', 'id': spec['id'], 'd': d, 'T': T, 'rho': f.rho,
                'G': float(spec['G']), 'Delta': float(spec['Delta']), 'm': len(f.b),
                'L': float(np.abs(f.s).max()), 'seed': int(spec['seed'])}
        proc.stdin.write((json.dumps(head) + '\n').encode('ascii'))
        proc.stdin.flush()
        fd, leftover = proc.stdout.fileno(), b''
        while True:
            raw_line, leftover = _readline_timed(fd, leftover, deadline)
            if not raw_line:
                failure = 'eof_without_result'
                break
            msg = json.loads(raw_line.decode('utf-8'))
            op = msg.get('op')
            if op == 'query':
                if queried >= T:
                    failure = f'query_budget_exceeded ({queried + 1} > {T})'
                    break
                x_q = _dec(msg.get('x_b64'), d)
                queried += 1
                reply = {'op': 'oracle', 'f': f.value(x_q), 'g_b64': _enc(f.subgradient(x_q))}
                proc.stdin.write((json.dumps(reply) + '\n').encode('ascii'))
                proc.stdin.flush()
            elif op == 'result':
                x_hat = _dec(msg.get('x_b64'), d)
                break
            elif op == 'error':
                failure = str(msg.get('error', 'runner_error'))[:200]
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
    row = {'id': spec['id'], 'family': spec['family'], 'regime': spec['regime'], 'd': d, 'T': T,
           'queried': queried, 'wall_s': wall, 'grad_norm_at_origin': initial}
    if failure is None and x_hat is not None:
        measured = moreau(f, x_hat)
        grad_norm = measured['grad_norm']
        return {**row, 'ok': True, 'reason': None, 'grad_norm': float(grad_norm),
                'measurement_floored': bool(measured['floored']),
                'error': error(grad_norm, initial)}
    return {**row, 'ok': False, 'reason': failure or 'unknown_failure', 'grad_norm': None,
            'error': float(ERROR_CAP)}


def aggregate(rows: list[dict]) -> dict:
    """Nested equal-weight mean: within (family, regime) cells, then over families."""
    from collections import defaultdict  # noqa: PLC0415
    cells: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        cells[(row['family'], row['regime'])].append(row['error'])
    families: dict[str, list[float]] = defaultdict(list)
    for (family, _), values in sorted(cells.items()):
        families[family].append(float(np.mean(values)))
    per_family = {k: float(np.mean(v)) for k, v in families.items()}
    return {'raw_error': float(np.mean(list(per_family.values()))) if per_family else ERROR_CAP,
            'families': per_family}


def summarise(rows: list[dict]) -> dict:
    agg = aggregate(rows)
    return {'E': agg['raw_error'], 'families': agg['families']}


def score_100(e: float, u: float, w: float) -> float:
    """U (weak) -> 0, W (strong) -> 50, E = 0 -> 100, piecewise linear; no failure-rate cliff above."""
    if not np.isfinite(e) or not np.isfinite(u) or not np.isfinite(w) or not 0 < w < u:
        return 0.0
    if e >= u:
        return 0.0
    if e >= w:
        return float(50.0 * (u - e) / (u - w))
    return float(min(100.0, 100.0 - 50.0 * e / w))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cases_json', type=Path)
    ap.add_argument('submission', type=Path)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--image', required=True)
    ap.add_argument('--cpuset', required=True)
    ap.add_argument('--cgroup-parent', required=True)
    ap.add_argument('--case-limit', type=float, default=60.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(args.cases_json.read_text())
    cases = raw['instances'] if isinstance(raw, dict) else raw
    docker_host = os.environ.get('DOCKER_HOST', 'unix:///var/run/docker.sock')
    scratch = Path('/data/tmp') if Path('/data/tmp').is_dir() else Path('/tmp')

    try:
        with sandbox(docker_host, args.image, args.cpuset, args.cgroup_parent, args.submission,
                     scratch, required=('run.sh',)) as (docker, cname):
            rows = [run_instance(docker, cname, sp, args.case_limit) for sp in cases]
    except SubmissionError as exc:
        summary = {'status': 'submission_failure', 'reason': str(exc), 'cases': len(cases),
                   'failures': len(cases), 'max_wall_s': 0.0, 'families': {}, 'rows': []}
        (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        return
    except OracleFault as exc:
        summary = {'status': 'infrastructure_failure', 'reason': str(exc), 'cases': len(cases),
                   'failures': len(cases), 'max_wall_s': 0.0, 'families': {}, 'rows': []}
        (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        sys.exit(2)

    failed = [r for r in rows if not r['ok']]
    summary = {'status': 'ok',  # no failure-rate cliff: a failed case takes the cap, see error()
               'reason': (f'{len(failed)} of {len(rows)} cases failed; first {failed[0]["id"]}: '
                          f'{failed[0]["reason"]}') if failed else None,
               'cases': len(rows), 'failures': len(failed),
               'max_wall_s': max((r['wall_s'] for r in rows), default=0.0),
               **summarise(rows), 'rows': rows}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('status', 'cases', 'failures', 'E', 'families')}))


if __name__ == '__main__':
    main()
