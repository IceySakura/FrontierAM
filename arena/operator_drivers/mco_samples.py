"""Host-side sample first-order oracle service for memory-convex-opt v1 during development.

Serves the 12 sample convex functions behind /run/mco-samples/oracle.sock so sample functions stay on the host:
  {"op": "list"} -> {"instances": [...]}
  {"op": "oracle", "instance": ID, "x_b64": ...} -> {"f": float, "g_b64": ...}
  {"op": "eval_final", "instance": ID, "x_b64": ...} -> {"f_hat": float, "f_init": float, "log10_subopt": float}

Usage: mco_samples.py SOCKET_DIR INSTANCES_JSON [CAP_MULT]
"""
from __future__ import annotations

import base64
import json
import os
import socketserver
import sys
import threading
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

if len(sys.argv) > 2:
    _gen_dir = Path(sys.argv[2]).resolve().parents[2] / 'generation'
else:
    _gen_dir = Path(__file__).resolve().parents[2] / 'tasks/memory-convex-opt/versions/v1/generation'
sys.path.insert(0, str(_gen_dir))
from mco_core import ConvexInstance, log10_subopt  # noqa: E402


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def _dec(b64: str, d: int) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != 8 * d:
        raise ValueError(f'byte length {len(raw)} != {8 * d}')
    arr = np.frombuffer(raw, dtype='<f8').copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError('non-finite x')
    nrm = float(np.linalg.norm(arr))
    if nrm > 1.0 + 1e-6:
        raise ValueError(f'||x||_2={nrm:.6g} > 1')
    return arr / nrm if nrm > 1.0 else arr


def main() -> None:
    directory, listing = Path(sys.argv[1]), Path(sys.argv[2])
    cap_mult = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    specs = {i['id']: i for i in json.loads(listing.read_text())['instances']}
    insts = {k: ConvexInstance(v) for k, v in specs.items()}
    caps = {k: max(20_000, cap_mult * int(v['T'])) for k, v in specs.items()}
    used = {k: 0 for k in specs}
    lock = threading.Lock()

    def answer(req: dict) -> dict:
        op = req.get('op')
        if op == 'list':
            return {'instances': [
                {'id': v['id'], 'family': v['family'], 'regime': v['regime'],
                 'd': v['d'], 'T': v['T'], 'M_bytes': v['M_bytes'], 'f_init': v['f_init']}
                for v in specs.values()
            ]}
        iid = req.get('instance')
        if iid not in insts:
            return {'error': f'unknown sample instance {iid}'}
        inst = insts[iid]
        d = inst.d
        if op == 'oracle':
            with lock:
                if used[iid] >= caps[iid]:
                    return {'error': f'sample query cap ({caps[iid]}) exhausted for {iid}'}
                used[iid] += 1
            x = _dec(req['x_b64'], d)
            f_val, g_vec = inst.oracle(x)
            return {'f': float(f_val), 'g_b64': _enc(g_vec)}
        if op == 'eval_final':
            x = _dec(req['x_b64'], d)
            f_hat, _ = inst.oracle(x)
            return {'f_hat': float(f_hat), 'f_init': float(inst.f_init),
                    'log10_subopt': float(log10_subopt(f_hat, inst.f_init))}
        return {'error': f'unknown op {op}'}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline()
            if not line:
                return
            try:
                rep = answer(json.loads(line.decode('utf-8')))
            except Exception as exc:
                rep = {'error': f'{type(exc).__name__}: {exc}'}
            self.wfile.write((json.dumps(rep) + '\n').encode('utf-8'))

    sock_path = directory / 'oracle.sock'
    if sock_path.exists():
        sock_path.unlink()

    class Server(socketserver.ThreadingUnixStreamServer):
        allow_reuse_address = True

    with Server(str(sock_path), Handler) as srv:
        sock_path.chmod(0o666)
        print('ready', flush=True)
        srv.serve_forever()


if __name__ == '__main__':
    main()
