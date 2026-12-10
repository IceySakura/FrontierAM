"""coordinate-oracle: how far f(x_N) - f* comes down within T coordinate-derivative calls.

The class is (H_0, H_1)-smooth convex (Lobanov, arXiv:2608.04884): ||grad^2 f(x)|| <= H_0 + H_1 (f(x) - f*),
so curvature may grow with the optimality gap. The resource is coordinate-derivative calls; one call
returns one grad_i f(x) and nothing else.

Protocol, JSON lines on the submission's stdin/stdout, one fresh ./run.sh per instance:

    driver -> {"op":"init", "id":..., "d":..., "T":..., "H0":..., "H1":..., "Delta0":..., "R":..., "seed":...}
    sub    -> {"op":"query", "i":..., "x_b64":...}       (at most T times; the T+1-st fails the instance)
    driver -> {"op":"oracle", "g": <grad_i f(x)>}
    sub    -> {"op":"result", "x_b64":...}

The oracle deliberately does NOT return f(x). A coordinate derivative here costs one row of work while a
function value costs the whole sum, so handing the value over for free would dissolve the premise the
task is about. The paper's own schedule needs only the declared constants, so nothing legitimate is lost;
this is also the trap the reference implementations fell into first, see generation/calibrate.py.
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

try:
    from .memory_convex_opt import OracleFault, SubmissionError, UID, _readline_timed, reset, sandbox
except ImportError:   # the grader runs this file as a standalone script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_convex_opt import OracleFault, SubmissionError, UID, _readline_timed, reset, sandbox

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tasks/coordinate-oracle/versions/v1/generation'))
from cdo_core import CoshRidgeSum  # noqa: E402

# A failed case takes the per-case error cap and that is the whole penalty (two-axis standard).
ERROR_CAP = 6.0


def _dec(b64: str, d: int) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != 8 * d:
        raise ValueError(f'expected {d} float64 values, got {len(raw) / 8}')
    x = np.frombuffer(raw, dtype='<f8').copy()
    if not np.all(np.isfinite(x)):
        raise ValueError('x contains non-finite values')
    return x


def instance(spec: dict) -> CoshRidgeSum:
    return CoshRidgeSum(np.asarray(spec['a']), np.asarray(spec['b']), float(spec['mu']))


def error(gap: float, start: float) -> float:
    """log10 of the shrinkage in the optimality gap, clipped to [0, ERROR_CAP]."""
    if not np.isfinite(gap) or gap <= 0.0:
        return 0.0
    return float(min(ERROR_CAP, max(0.0, np.log10(max(gap, 1e-18) / max(start, 1e-18)) + ERROR_CAP)))


def run_instance(docker: list[str], cname: str, spec: dict, case_limit: float) -> dict:
    d, T = int(spec['d']), int(spec['T'])
    try:
        f = instance(spec)
        fstar, start = float(spec['f_star']), float(spec['gap_at_origin'])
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
        head = {'op': 'init', 'id': spec['id'], 'd': d, 'T': T, 'H0': spec['H0'], 'H1': spec['H1'],
                'Delta0': start, 'R': spec['R'], 'seed': int(spec['seed'])}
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
                i = int(msg.get('i', -1))
                if not 0 <= i < d:
                    failure = f'coordinate {i} outside 0..{d - 1}'
                    break
                x_q = _dec(msg.get('x_b64'), d)
                queried += 1
                proc.stdin.write((json.dumps({'op': 'oracle', 'g': f.partial(x_q, i)}) + '\n').encode('ascii'))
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
           'queried': queried, 'wall_s': wall, 'gap_at_origin': start}
    if failure is None and x_hat is not None:
        gap = f.value(x_hat) - fstar
        return {**row, 'ok': True, 'reason': None, 'gap': float(gap), 'error': error(gap, start)}
    return {**row, 'ok': False, 'reason': failure or 'unknown_failure', 'gap': None,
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


def score_100(e: float, u: float, w: float) -> float:
    """U (weak) -> 0, W (strong) -> 50, E = 0 -> 100, piecewise linear; no failure-rate cliff."""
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
    ap.add_argument('--case-limit', type=float, default=120.0)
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
    agg = aggregate(rows)
    summary = {'status': 'ok',   # no failure-rate cliff: a failed case takes the cap, see error()
               'reason': (f'{len(failed)} of {len(rows)} cases failed; first {failed[0]["id"]}: '
                          f'{failed[0]["reason"]}') if failed else None,
               'cases': len(rows), 'failures': len(failed),
               'max_wall_s': max((r['wall_s'] for r in rows), default=0.0),
               'E': agg['raw_error'], 'families': agg['families'], 'rows': rows}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('status', 'cases', 'failures', 'E', 'families')}))


if __name__ == '__main__':
    main()
