#!/usr/bin/env python3
"""Run a submission locally against the 12 host-served sample instances (/run/sfm-samples/oracle.sock).

Usage: python3 /workspace/tools/local_eval.py [SUBMISSION_DIR] [--ids ID ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SOCK = Path('/run/sfm-samples/oracle.sock')
SAMPLES = Path('/workspace/samples/samples.json')
ERROR_CAP = 1.0
EXACT_ABS_TOL = 1e-12


def rpc(sock_file_r, sock_file_w, req: dict) -> dict:
    sock_file_w.write((json.dumps(req) + '\n').encode('ascii'))
    sock_file_w.flush()
    line = sock_file_r.readline()
    if not line:
        raise EOFError('sample oracle closed connection')
    return json.loads(line.decode('ascii'))


def messages(stream, deadline):
    buf = bytearray()
    with selectors.DefaultSelector() as sel:
        sel.register(stream, selectors.EVENT_READ)
        while time.monotonic() < deadline:
            i = buf.find(b'\n')
            if i >= 0:
                line = bytes(buf[:i]).strip()
                del buf[:i + 1]
                if line:
                    yield json.loads(line.decode('ascii'))
                continue
            if not sel.select(timeout=max(0, deadline - time.monotonic())):
                break
            chunk = os.read(stream.fileno(), 65536)
            if not chunk:
                return
            buf.extend(chunk)
    raise TimeoutError('wall limit exceeded')


def eval_one(submission: Path, inst: dict, sock_r, sock_w) -> dict:
    n, t_max = int(inst['n']), int(inst['t_max'])
    t0 = time.monotonic()
    deadline = t0 + min(30.0, max(5.0, 1.5 * inst['strong_wall_s']))
    proc = subprocess.Popen(
        ['./run.sh'], cwd=submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    queried = 0
    try:
        proc.stdin.write((json.dumps({
            'op': 'init', 'id': inst['id'], 'n': n, 't_max': t_max, 'time_limit_s': 30.0,
        }) + '\n').encode('ascii'))
        proc.stdin.flush()
        result_msg = None
        for msg in messages(proc.stdout, deadline):
            op = msg.get('op')
            if op == 'eval':
                sets = msg.get('sets')
                if not isinstance(sets, list) or len(sets) == 0:
                    raise RuntimeError('eval requires a non-empty list of sets')
                count = len(sets)
                if queried + count > t_max:
                    raise RuntimeError(f'query limit exceeded: {queried} + {count} > {t_max}')
                rep = rpc(sock_r, sock_w, {'op': 'eval', 'instance': inst['id'], 'sets': sets})
                if 'error' in rep:
                    raise RuntimeError(rep['error'])
                queried += count
                proc.stdin.write((json.dumps({'op': 'values', 'values': rep['values']}) + '\n').encode('ascii'))
                proc.stdin.flush()
            elif op == 'eval_bits':
                count = msg.get('count')
                if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                    raise RuntimeError('eval_bits count must be a positive integer')
                if queried + count > t_max:
                    raise RuntimeError(f'query limit exceeded: {queried} + {count} > {t_max}')
                rep = rpc(sock_r, sock_w, {
                    'op': 'eval_bits', 'instance': inst['id'], 'count': count, 'bits_b64': msg['bits_b64'],
                })
                if 'error' in rep:
                    raise RuntimeError(rep['error'])
                queried += count
                proc.stdin.write((json.dumps({'op': 'values', 'values': rep['values']}) + '\n').encode('ascii'))
                proc.stdin.flush()
            elif op == 'done':
                result_msg = msg
                break
            else:
                raise RuntimeError(f'unknown op {op!r}')
        proc.stdin.close()
        if result_msg is None:
            raise RuntimeError('no done returned')
        exit_code = proc.wait(timeout=min(5, max(0, deadline - time.monotonic())))
        if exit_code:
            raise RuntimeError(f'candidate exited with status {exit_code} after done')
        ev = rpc(sock_r, sock_w, {
            'op': 'eval_subset', 'instance': inst['id'], 'subset': result_msg['subset'],
        })
        if 'error' in ev:
            raise RuntimeError(ev['error'])
        ok = math.isclose(ev['f_hat'], ev['f_star'], rel_tol=0.0, abs_tol=EXACT_ABS_TOL)
        return {
            'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'], 'ok': ok,
            'reason': None if ok else 'submitted subset is not an exact minimizer',
            'queried': queried, 't_max': t_max, 'wall_s': round(time.monotonic() - t0, 3),
            'f_hat': ev['f_hat'], 'error': queried / t_max if ok else ERROR_CAP,
        }
    except Exception as exc:
        return {
            'id': inst['id'], 'family': inst['family'], 'regime': inst['regime'], 'ok': False,
            'reason': str(exc), 'queried': queried, 't_max': t_max,
            'wall_s': round(time.monotonic() - t0, 3), 'error': ERROR_CAP,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()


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
        if len(instances) != len(wanted):
            parser.error('unknown sample ID in --ids')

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
            f"{r['id']:22s} {r['family']:15s} {r['regime']:8s} | q={r['queried']:4d}/{r['t_max']:4d} "
            f"| err={r['error']:.4f} (strong={ref['strong_error']:.4f}, "
            f"weak={ref['weak_error']:.4f}) | {r['wall_s']:.2f}s | {status}"
        )

    def agg(vals_by_row):
        fr = defaultdict(lambda: defaultdict(list))
        for r, v in vals_by_row:
            fr[r['family']][r['regime']].append(v)
        return sum(sum(sum(vs) / len(vs) for vs in regs.values()) / len(regs) for regs in fr.values()) / len(fr)

    E = agg([(r, r['error']) for r in rows])
    W = agg([(r, by_id[r['id']]['strong_error']) for r in rows])
    U = agg([(r, by_id[r['id']]['weak_error']) for r in rows])
    sc = 0.0 if E >= U or not 0 < W < U else (50.0 * (U - E) / (U - W) if E >= W else 100.0 - 50.0 * E / W)
    print(f'\nSamples summary: E={E:.4f} (weak U={U:.4f}, strong W={W:.4f}) -> {sc:.1f} / 100')


if __name__ == '__main__':
    main()
