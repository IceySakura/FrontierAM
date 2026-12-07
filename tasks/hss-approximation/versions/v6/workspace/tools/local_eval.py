#!/usr/bin/env python3
"""Run a submission locally against the 12 host-served sample instances (/run/hss-samples/oracle.sock).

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

SOCK = Path('/run/hss-samples/oracle.sock')
SAMPLES = Path('/workspace/samples/samples.json')


def rpc(sock_file_r, sock_file_w, req: dict) -> dict:
    sock_file_w.write((json.dumps(req) + '\n').encode('ascii'))
    sock_file_w.flush()
    line = sock_file_r.readline()
    if not line:
        raise EOFError('sample oracle closed connection')
    return json.loads(line.decode('ascii'))


def eval_one(submission: Path, inst: dict, sock_r, sock_w) -> dict:
    N, L, k, budget = int(inst['N']), int(inst['L']), int(inst['k']), int(inst['budget'])
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ['./run.sh'], cwd=submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    queried = 0
    try:
        proc.stdin.write((json.dumps({
            'op': 'init', 'id': inst['id'], 'N': N, 'L': L, 'k': k, 'budget': budget, 'time_limit_s': 30.0,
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
            if op in ('matvec', 'rmatvec'):
                cols = int(msg.get('cols', 0))
                if cols <= 0 or queried + cols > budget:
                    raise RuntimeError(f'budget exceeded: {queried} + {cols} > {budget}')
                rep = rpc(sock_r, sock_w, {'op': op, 'instance': inst['id'], 'cols': cols, 'data_b64': msg['data_b64']})
                if 'error' in rep:
                    raise RuntimeError(rep['error'])
                queried += cols
                proc.stdin.write((json.dumps({'op': 'values', 'data_b64': rep['data_b64']}) + '\n').encode('ascii'))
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
            'op': 'eval_hss', 'instance': inst['id'],
            'D0': result_msg['D0'], 'U': result_msg['U'], 'V': result_msg['V'], 'D': result_msg['D'],
        })
        if 'error' in ev:
            raise RuntimeError(ev['error'])
        return {'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'], 'ok': True,
                'queried': queried, 'budget': budget, 'wall_s': round(time.monotonic() - t0, 3),
                'log10_excess': ev['log10_excess']}
    except Exception as exc:
        if proc.poll() is None:
            proc.kill()
        return {'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'], 'ok': False,
                'reason': str(exc), 'queried': queried, 'budget': budget,
                'wall_s': round(time.monotonic() - t0, 3), 'log10_excess': 3.0}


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
        print(f"{r['id']:26s} {r['family']:19s} {r['regime']:8s} | q={r['queried']:3d}/{r['budget']:3d} "
              f"| log10={r['log10_excess']:.3f} (strong={ref['strong_log10_excess']:.3f}, weak={ref['weak_log10_excess']:.3f}) "
              f"| {r['wall_s']:.2f}s | {status}")

    def agg(vals_by_row):
        fr = defaultdict(lambda: defaultdict(list))
        for r, v in vals_by_row:
            fr[r['family']][r['regime']].append(v)
        return sum(sum(sum(vs)/len(vs) for vs in regs.values())/len(regs) for regs in fr.values()) / len(fr)

    E = agg([(r, r['log10_excess']) for r in rows])
    W = agg([(r, by_id[r['id']]['strong_log10_excess']) for r in rows])
    U = agg([(r, by_id[r['id']]['weak_log10_excess']) for r in rows])
    n_fail = sum(not r['ok'] for r in rows)
    sc = 0.0 if (n_fail * 4 > len(rows) or E >= U) else (50.0 * (U - E) / (U - W) if E >= W else 100.0 - 50.0 * E / W)
    print(f'\nSamples summary: {len(rows)-n_fail}/{len(rows)} OK | E={E:.4f} (weak U={U:.4f}, strong W={W:.4f}) -> {sc:.1f} / 100')


if __name__ == '__main__':
    main()
