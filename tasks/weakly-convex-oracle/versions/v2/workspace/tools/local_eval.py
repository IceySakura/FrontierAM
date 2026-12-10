#!/usr/bin/env python3
"""Runs your submission on the 24 samples under the official protocol and scores it by the official rule.

Same message format, same budget enforcement and the same per-instance error as the real grader; the
difference is only that it runs here rather than in the evaluation sandbox, and that 24 samples is far too
few to read as a score. Use it to check that your program speaks the protocol and respects the budget.

Usage: local_eval.py SUBMISSION_DIR [--instances PATH]
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys

from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ERROR_CAP = 3.0


def enc(x: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(x, dtype='<f8').tobytes()).decode('ascii')


def dec(b64: str, d: int) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != 8 * d:
        raise ValueError(f'expected {d} float64 values, got {len(raw) / 8}')
    x = np.frombuffer(raw, dtype='<f8').copy()
    if not np.all(np.isfinite(x)):
        raise ValueError('non-finite point')
    return x


class Instance:
    """f(x) = max over the pieces, with the convex floor as piece 0 (s = -gamma)."""

    def __init__(self, spec: dict):
        a, b = np.asarray(spec['a'], float), np.asarray(spec['b'], float)
        v, s = np.asarray(spec['v'], float), np.asarray(spec['s'], float)
        self.a = np.vstack([np.zeros((1, a.shape[1])), a])
        self.b = np.concatenate([[0.0], b])
        self.v = np.vstack([np.zeros((1, a.shape[1])), v])
        self.s = np.concatenate([[-float(spec['gamma'])], s])
        self.rho = float(spec['rho'])

    def pieces(self, x: np.ndarray) -> np.ndarray:
        diff = x[None, :] - self.v
        return self.a @ x + self.b - self.s * (np.sqrt(1.0 + np.einsum('ij,ij->i', diff, diff)) - 1.0)

    def value(self, x: np.ndarray) -> float:
        return float(self.pieces(x).max())

    def subgradient(self, x: np.ndarray) -> np.ndarray:
        diff = x[None, :] - self.v
        scale = self.s / np.sqrt(1.0 + np.einsum('ij,ij->i', diff, diff))
        return (self.a - scale[:, None] * diff)[int(np.argmax(self.pieces(x)))]

    def moreau_grad_norm(self, x: np.ndarray, iterations: int = 4000) -> float:
        """2 rho ||x - prox(x)||; the subproblem is rho-strongly convex, see the task statement."""
        rho = self.rho
        z = x.copy()
        best_z, best = z.copy(), self.value(z) + rho * float((x - z) @ (x - z))
        for k in range(1, iterations + 1):
            z = z - (self.subgradient(z) + 2.0 * rho * (z - x)) / (2.0 * rho * k)
            value = self.value(z) + rho * float((x - z) @ (x - z))
            if value < best:
                best_z, best = z.copy(), value
        return 2.0 * rho * float(np.linalg.norm(x - best_z))


def run_one(submission: Path, spec: dict, timeout: float) -> dict:
    inst = Instance(spec)
    d, T = int(spec['d']), int(spec['T'])
    proc = subprocess.Popen(['./run.sh'], cwd=submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    queried, x_hat, failure = 0, None, None
    try:
        head = {'op': 'init', 'id': spec['id'], 'd': d, 'T': T, 'rho': spec['rho'], 'G': spec['G'],
                'Delta': spec['Delta'], 'm': spec['m'], 'L': spec['L_component'], 'seed': spec['seed']}
        proc.stdin.write(json.dumps(head) + '\n')
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                failure = 'eof_without_result'
                break
            msg = json.loads(line)
            if msg.get('op') == 'query':
                if queried >= T:
                    failure = f'query_budget_exceeded ({queried + 1} > {T})'
                    break
                x = dec(msg['x_b64'], d)
                queried += 1
                proc.stdin.write(json.dumps({'op': 'oracle', 'f': inst.value(x),
                                             'g_b64': enc(inst.subgradient(x))}) + '\n')
                proc.stdin.flush()
            elif msg.get('op') == 'result':
                x_hat = dec(msg['x_b64'], d)
                break
            else:
                failure = f'unexpected op {msg.get("op")}'
                break
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.kill()

    if failure is None and x_hat is not None:
        gn = inst.moreau_grad_norm(x_hat)
        e = float(min(ERROR_CAP, max(0.0, np.log10(max(gn, 1e-15) /
                                                   max(spec['grad_norm_at_origin'], 1e-15)) + ERROR_CAP)))
        return {'id': spec['id'], 'family': spec['family'], 'regime': spec['regime'], 'ok': True,
                'queried': queried, 'grad_norm': gn, 'error': e}
    return {'id': spec['id'], 'family': spec['family'], 'regime': spec['regime'], 'ok': False,
            'queried': queried, 'reason': failure, 'error': ERROR_CAP}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('submission', type=Path)
    ap.add_argument('--instances', type=Path, default=HERE.parent / 'samples/instances.json')
    ap.add_argument('--timeout', type=float, default=60.0)
    args = ap.parse_args()

    specs = json.loads(args.instances.read_text())['instances']
    rows = [run_one(args.submission.resolve(), sp, args.timeout) for sp in specs]
    cells: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        cells[(row['family'], row['regime'])].append(row['error'])
    families: dict[str, list[float]] = defaultdict(list)
    for (family, _), values in sorted(cells.items()):
        families[family].append(float(np.mean(values)))
    per_family = {k: float(np.mean(v)) for k, v in families.items()}
    E = float(np.mean(list(per_family.values())))

    failed = [r for r in rows if not r['ok']]
    for row in failed:
        print(f'  FAILED {row["id"]}: {row["reason"]}', file=sys.stderr)
    print(json.dumps({'E': round(E, 4), 'families': {k: round(v, 4) for k, v in per_family.items()},
                      'cases': len(rows), 'failures': len(failed)}, indent=1))
    print('\n24 samples is far too few to read as a score; this only checks the protocol and the budget.',
          file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
