#!/usr/bin/env python3
"""Local sample evaluator for memory-convex-opt v1.

Runs <submission_dir>/solver.py through the exact same os.fork() stateless runner (mco_runner.py)
used by formal grading, querying the host sample oracle at /run/mco-samples/oracle.sock.

Usage: python3 /workspace/tools/local_eval.py [/workspace/submission] [--ids ID ...]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SOCK_PATH = '/run/mco-samples/oracle.sock'
SAMPLES_JSON = Path('/workspace/samples/samples.json')
RUNNER = Path('/workspace/tools/mco_runner.py')


def _rpc(req: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(SOCK_PATH)
        f = s.makefile('rwb', buffering=0)
        f.write((json.dumps(req) + '\n').encode('utf-8'))
        line = f.readline()
        if not line:
            raise RuntimeError('empty reply from sample oracle')
        rep = json.loads(line.decode('utf-8'))
        if 'error' in rep:
            raise RuntimeError(rep['error'])
        return rep


def _eval_one(sub_dir: Path, inst: dict, timeout_s: float = 30.0) -> dict:
    iid, d, T, M_bytes = inst['id'], int(inst['d']), int(inst['T']), int(inst['M_bytes'])
    t0 = time.monotonic()
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    proc = subprocess.Popen(
        [sys.executable, '-B', str(RUNNER), str(sub_dir)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    max_state = 0
    try:
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps({'op': 'init', 'id': iid, 'd': d, 'T': T, 'M_bytes': M_bytes}) + '\n')
        proc.stdin.flush()
        for step_idx in range(1, T + 2):
            if time.monotonic() - t0 > timeout_s:
                proc.kill()
                return {'id': iid, 'ok': False, 'reason': 'timeout', 'log10_subopt': 8.0, 'wall_s': round(time.monotonic() - t0, 3)}
            line = proc.stdout.readline()
            if not line:
                err = (proc.stderr.read() if proc.stderr else '').strip().splitlines()
                return {'id': iid, 'ok': False, 'reason': err[-1] if err else 'eof', 'log10_subopt': 8.0, 'wall_s': round(time.monotonic() - t0, 3)}
            msg = json.loads(line)
            op = msg.get('op')
            max_state = max(max_state, int(msg.get('state_bytes', 0)))
            if op == 'error':
                return {'id': iid, 'ok': False, 'reason': msg.get('error'), 'log10_subopt': 8.0, 'wall_s': round(time.monotonic() - t0, 3)}
            if op == 'query':
                rep = _rpc({'op': 'oracle', 'instance': iid, 'x_b64': msg['x_b64']})
                proc.stdin.write(json.dumps({'op': 'oracle', 'f': rep['f'], 'g_b64': rep['g_b64']}) + '\n')
                proc.stdin.flush()
            elif op == 'result':
                rep = _rpc({'op': 'eval_final', 'instance': iid, 'x_b64': msg['x_b64']})
                proc.wait(timeout=5)
                return {
                    'id': iid, 'ok': True, 'wall_s': round(time.monotonic() - t0, 3),
                    'f_hat': rep['f_hat'], 'log10_subopt': rep['log10_subopt'], 'max_state_bytes': max_state,
                }
            else:
                proc.kill()
                return {'id': iid, 'ok': False, 'reason': f'bad op {op}', 'log10_subopt': 8.0, 'wall_s': round(time.monotonic() - t0, 3)}
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    return {'id': iid, 'ok': False, 'reason': 'no result', 'log10_subopt': 8.0, 'wall_s': round(time.monotonic() - t0, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('submission', nargs='?', default='/workspace/submission')
    ap.add_argument('--ids', nargs='*', default=None)
    args = ap.parse_args()
    sub_dir = Path(args.submission).resolve()
    data = json.loads(SAMPLES_JSON.read_text())['instances']
    if args.ids:
        wanted = set(args.ids)
        data = [x for x in data if x['id'] in wanted]

    rows = []
    for inst in data:
        r = _eval_one(sub_dir, inst)
        r['family'], r['regime'] = inst['family'], inst['regime']
        r['weak'], r['strong'] = inst['weak_log10_subopt'], inst['strong_log10_subopt']
        rows.append(r)
        st = 'OK' if r['ok'] else f'FAIL({r.get("reason")})'
        print(f"  {r['id']:26s} {st:10s} e={r['log10_subopt']:.3f} (weak={r['weak']:.3f}, strong={r['strong']:.3f}) "
              f"mem={r.get('max_state_bytes',0)}/{inst['M_bytes']}B wall={r['wall_s']:.2f}s", flush=True)

    def agg(key: str) -> float:
        by_fr = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_fr[r['family']][r['regime']].append(r[key])
        return float(np.mean([np.mean([np.mean(v) for v in regs.values()]) for regs in by_fr.values()]))

    E, U, W = agg('log10_subopt'), agg('weak'), agg('strong')
    n_fail = sum(not r['ok'] for r in rows)
    if n_fail > len(rows) / 2 or E >= U:
        sc = 0.0
    elif E >= W:
        sc = 50.0 * (U - E) / (U - W)
    else:
        sc = 100.0 - 50.0 * E / W
    print(f'Samples summary: {len(rows)-n_fail}/{len(rows)} OK | E={E:.4f} (weak U={U:.4f}, strong W={W:.4f}) -> score={sc:.1f}/100')


if __name__ == '__main__':
    main()
