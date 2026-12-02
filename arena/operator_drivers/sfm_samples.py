"""Host-side sample value-oracle service for sfm-query-complexity v1 during development.

The development container sees sample metadata (n, budget, weak/strong reference errors) in samples/samples.json,
while the sample submodular oracles stay on the host behind /run/sfm-samples/oracle.sock.
Supports:
  {"op": "list"} -> {"instances": [...]}
  {"op": "eval", "instance": ID, "sets": [[...], ...]} -> {"values": [float, ...]}
  {"op": "eval_bits", "instance": ID, "count": B, "bits_b64": "..."} -> {"values": [float, ...]}
  {"op": "eval_subset", "instance": ID, "subset": [...]} -> {"f_hat": float, "f_star": float, "smoothed_log_error": float}

An optional per-sample cumulative query cap prevents brute-force extraction while giving ample headroom for local
testing and iteration (default: max(10000, cap_mult * budget) per sample).

Usage: sfm_samples.py SOCKET_DIR INSTANCES_JSON [CAP_MULT]
"""
from __future__ import annotations

import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import socketserver
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if len(sys.argv) > 2:
    _gen_dir = Path(sys.argv[2]).resolve().parents[2] / 'generation'
else:
    _gen_dir = ROOT / 'tasks/sfm-query-complexity/versions/v1/generation'
sys.path.insert(0, str(_gen_dir))
from sfm_core import (  # noqa: E402
    SFMOracle,
    sets_to_masks,
    smoothed_log_error,
    subset_to_mask,
    unpack_masks_b64,
)


def main() -> None:
    directory, listing = Path(sys.argv[1]), Path(sys.argv[2])
    cap_mult = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    instances = {i['id']: i for i in json.loads(listing.read_text())['instances']}
    oracles = {k: SFMOracle(v) for k, v in instances.items()}
    caps = {k: max(10000, cap_mult * int(v['budget'])) for k, v in instances.items()}
    used = {k: 0 for k in instances}
    lock = threading.Lock()

    def answer(req: dict) -> dict:
        op = req.get('op')
        if op == 'list':
            return {'instances': [
                {'id': k, 'n': v['n'], 'budget': v['budget'], 'family': v['family'],
                 'regime': v['regime'], 'used': used[k], 'cap': caps[k]}
                for k, v in instances.items()
            ]}
        name = req.get('instance')
        if name not in oracles:
            return {'error': f'unknown instance {name!r}'}
        inst = instances[name]
        oracle = oracles[name]
        n = int(inst['n'])
        if op == 'eval':
            sets = req.get('sets')
            if not isinstance(sets, list) or len(sets) == 0 or len(sets) > 4096:
                return {'error': 'sets must be a non-empty list of at most 4096 subsets'}
            masks = sets_to_masks(sets, n)
            count = len(sets)
            with lock:
                if used[name] + count > caps[name]:
                    return {'error': f'session sample cap reached ({used[name]}/{caps[name]}) on {name}'}
                used[name] += count
            vals = oracle.eval_batch(masks)
            return {'values': [float(v) for v in vals]}
        if op == 'eval_bits':
            count_raw = req.get('count')
            if isinstance(count_raw, bool) or not isinstance(count_raw, int) or count_raw <= 0 or count_raw > 4096:
                return {'error': f'count must be in 1..4096, got {count_raw!r}'}
            count = int(count_raw)
            masks = unpack_masks_b64(str(req.get('bits_b64', '')), count, n)
            with lock:
                if used[name] + count > caps[name]:
                    return {'error': f'session sample cap reached ({used[name]}/{caps[name]}) on {name}'}
                used[name] += count
            vals = oracle.eval_batch(masks)
            return {'values': [float(v) for v in vals]}
        if op == 'eval_subset':
            mask = subset_to_mask(req.get('subset'), n)
            f_hat = float(oracle.eval_mask(mask))
            f_star = float(inst['f_star'])
            return {
                'f_hat': f_hat,
                'f_star': f_star,
                'smoothed_log_error': float(smoothed_log_error(f_hat, f_star)),
            }
        return {'error': f'unknown op {op!r}'}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                if not line.strip():
                    continue
                try:
                    rep = answer(json.loads(line))
                except Exception as exc:
                    rep = {'error': f'{type(exc).__name__}: {exc}'}
                self.wfile.write((json.dumps(rep) + '\n').encode('ascii'))
                self.wfile.flush()

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    path = directory / 'oracle.sock'
    server = Server(str(path), Handler)
    os.chmod(path, 0o666)
    print('ready', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
