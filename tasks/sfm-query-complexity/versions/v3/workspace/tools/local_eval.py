#!/usr/bin/env python3
"""Run a submission locally against the 12 host-served sample instances (/run/sfm-samples/oracle.sock).

Usage: python3 /workspace/tools/local_eval.py [SUBMISSION_DIR] [--ids ID ...]
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SOCK = Path('/run/sfm-samples/oracle.sock')
SAMPLES = Path('/workspace/samples/samples.json')
ERROR_CAP = 1.0


def rpc(sock_file_r, sock_file_w, req: dict) -> dict:
    sock_file_w.write((json.dumps(req) + '\n').encode('ascii'))
    sock_file_w.flush()
    line = sock_file_r.readline()
    if not line:
        raise EOFError('sample oracle closed connection')
    return json.loads(line.decode('ascii'))


def eval_one(submission: Path, inst: dict, sock_r, sock_w) -> dict:
    n, budget = int(inst['n']), int(inst['budget'])
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ['./run.sh'], cwd=submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    queried = 0
    try:
        proc.stdin.write((json.dumps({
            'op': 'init', 'id': inst['id'], 'n': n, 'budget': budget, 'time_limit_s': 30.0,
        }) + '\n').encode('ascii'))
        proc.stdin.flush()
        result_msg = None
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            if not line.strip():
                continue
            msg = json.loads(line.decode('ascii'))
            op = msg.get('op')
            if op == 'eval':
                sets = msg.get('sets')
                if not isinstance(sets, list) or len(sets) == 0:
                    raise RuntimeError('eval requires a non-empty list of sets')
                count = len(sets)
                if queried + count > budget:
                    raise RuntimeError(f'budget exceeded: {queried} + {count} > {budget}')
                rep = rpc(sock_r, sock_w, {'op': 'eval', 'instance': inst['id'], 'sets': sets})
                if 'error' in rep:
                    raise RuntimeError(rep['error'])
                queried += count
                proc.stdin.write((json.dumps({'op': 'values', 'values': rep['values']}) + '\n').encode('ascii'))
                proc.stdin.flush()
            elif op == 'eval_bits':
                count = int(msg.get('count', 0))
                if count <= 0 or queried + count > budget:
                    raise RuntimeError(f'budget exceeded: {queried} + {count} > {budget}')
                rep = rpc(sock_r, sock_w, {
                    'op': 'eval_bits', 'instance': inst['id'], 'count': count, 'bits_b64': msg['bits_b64'],
                })
                if 'error' in rep:
                    raise RuntimeError(rep['error'])
                queried += count
                proc.stdin.write((json.dumps({'op': 'values', 'values': rep['values']}) + '\n').encode('ascii'))
                proc.stdin.flush()
            elif op == 'result':
                result_msg = msg
                break
            else:
                raise RuntimeError(f'unknown op {op!r}')
        proc.stdin.close()
        proc.wait(timeout=5)
        if result_msg is None:
            err = proc.stderr.read().decode('utf-8', 'replace').strip()[-200:]
            raise RuntimeError(f'no result returned (stderr: {err})')
        ev = rpc(sock_r, sock_w, {
            'op': 'eval_subset', 'instance': inst['id'], 'subset': result_msg['subset'],
        })
        if 'error' in ev:
            raise RuntimeError(ev['error'])
        return {
            'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'], 'ok': True,
            'queried': queried, 'budget': budget, 'wall_s': round(time.monotonic() - t0, 3),
            'f_hat': ev['f_hat'], 'smoothed_log_error': ev['smoothed_log_error'],
        }
    except Exception as exc:
        if proc.poll() is None:
            proc.kill()
        return {
            'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'], 'ok': False,
            'reason': str(exc), 'queried': queried, 'budget': budget,
            'wall_s': round(time.monotonic() - t0, 3), 'smoothed_log_error': ERROR_CAP,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('submission', nargs='?', type=Path, default=Path('/workspace/submission'))
    parser.add_argument('--ids', nargs='*')
    args = parser.parse_args()

    data = json.loads(SAMPLES.read_text())
    instances = data['instances']
    if args.ids:
        wanted = set(args.ids)
        instances = [i for i in instances if i['id'] in wanted]

    if (args.submission / 'build.sh').is_file():
        done = subprocess.run(['bash', 'build.sh'], cwd=args.submission)
        if done.returncode != 0:
            sys.exit(f'build.sh failed with exit {done.returncode}')

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(SOCK))
    sock_r = sock.makefile('rb')
    sock_w = sock.makefile('wb')
    try:
        rows = [eval_one(args.submission, inst, sock_r, sock_w) for inst in instances]
    finally:
        sock_r.close()
        sock_w.close()
        sock.close()

    by_id = {i['id']: i for i in instances}
    for r in rows:
        ref = by_id[r['id']]
        status = 'OK' if r['ok'] else f'FAIL ({r["reason"]})'
        print(
            f"{r['id']:22s} {r['family']:15s} {r['regime']:8s} | q={r['queried']:4d}/{r['budget']:4d} "
            f"| err={r['smoothed_log_error']:.4f} (strong={ref['strong_smoothed_log_error']:.4f}, "
            f"weak={ref['weak_smoothed_log_error']:.4f}) | {r['wall_s']:.2f}s | {status}"
        )

    def agg(vals_by_row):
        fr = defaultdict(lambda: defaultdict(list))
        for r, v in vals_by_row:
            fr[r['family']][r['regime']].append(v)
        return sum(sum(sum(vs) / len(vs) for vs in regs.values()) / len(regs) for regs in fr.values()) / len(fr)

    E = agg([(r, r['smoothed_log_error']) for r in rows])
    W = agg([(r, by_id[r['id']]['strong_smoothed_log_error']) for r in rows])
    U = agg([(r, by_id[r['id']]['weak_smoothed_log_error']) for r in rows])
    sc = 0.0 if E >= U else (50.0 * (U - E) / (U - W) if E >= W else 100.0 - 50.0 * E / W)
    print(f'\nSamples summary: E={E:.4f} (weak U={U:.4f}, strong W={W:.4f}) -> {sc:.1f} / 100')


if __name__ == '__main__':
    main()
