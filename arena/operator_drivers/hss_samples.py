"""Host-side sample matvec oracle service for hss-approximation v1 during development.

The development container sees sample metadata (N, L, k, budget, lb_frob2, weak/strong reference errors) in
samples/samples.json, while the sample matrices themselves stay on the host behind /run/hss-samples/oracle.sock.
Supports:
  {"op": "list"} -> {"instances": [...]}
  {"op": "matvec" | "rmatvec", "instance": ID, "cols": s, "data_b64": ...} -> {"data_b64": ...}
  {"op": "eval_hss", "instance": ID, "D0": b64, "U": [...], "V": [...], "D": [...]}
      -> {"err_frob2": float, "lb_frob2": float, "log10_excess": float}

An optional per-sample cumulative matvec cap prevents brute-force extraction of full sample matrices while giving
ample headroom for local testing and iteration (default: max(2000, 12 * budget) per sample).

Usage: hss_samples.py SOCKET_DIR INSTANCES_JSON [CAP_MULT]
"""
from __future__ import annotations

import base64
import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import socketserver
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if len(sys.argv) > 2:
    _gen_dir = Path(sys.argv[2]).resolve().parents[2] / 'generation'
else:
    _gen_dir = ROOT / 'tasks/hss-approximation/versions/v1/generation'
sys.path.insert(0, str(_gen_dir))
from hss_core import ERROR_CAP, HSSFactors, expand_hss, log10_excess, make_matrix  # noqa: E402


def _decode(b64: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'), validate=True)
    if len(raw) != int(np.prod(shape)) * 8:
        raise ValueError(f'byte length mismatch for shape {shape}')
    arr = np.frombuffer(raw, dtype='<f8').reshape(shape).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError('non-finite values in input')
    return arr


def _encode(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def main() -> None:
    directory, listing = Path(sys.argv[1]), Path(sys.argv[2])
    cap_mult = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    instances = {i['id']: i for i in json.loads(listing.read_text())['instances']}
    matrices = {k: make_matrix(v) for k, v in instances.items()}
    caps = {k: max(2000, cap_mult * int(v['budget'])) for k, v in instances.items()}
    used = {k: 0 for k in instances}
    lock = threading.Lock()

    def answer(req: dict) -> dict:
        op = req.get('op')
        if op == 'list':
            return {'instances': [
                {'id': k, 'N': v['N'], 'L': v['L'], 'k': v['k'], 'budget': v['budget'],
                 'family': v['family'], 'regime': v['regime'], 'used': used[k], 'cap': caps[k]}
                for k, v in instances.items()
            ]}
        name = req.get('instance')
        if name not in matrices:
            return {'error': f'unknown instance {name!r}'}
        inst = instances[name]
        A = matrices[name]
        N, L, k = int(inst['N']), int(inst['L']), int(inst['k'])
        if op in ('matvec', 'rmatvec'):
            cols = int(req.get('cols', 0))
            if cols <= 0 or cols > 512:
                return {'error': f'cols must be in 1..512, got {cols}'}
            X = _decode(req.get('data_b64'), (N, cols))
            with lock:
                if used[name] + cols > caps[name]:
                    return {'error': f'session sample cap reached ({used[name]}/{caps[name]}) on {name}'}
                used[name] += cols
            Y = (A @ X) if op == 'matvec' else (A.T @ X)
            return {'data_b64': _encode(Y)}
        if op == 'eval_hss':
            D0 = _decode(req.get('D0'), (2 * k, 2 * k))
            U_raw, V_raw, D_raw = req.get('U'), req.get('V'), req.get('D')
            if not (isinstance(U_raw, list) and len(U_raw) == L and len(V_raw) == L and len(D_raw) == L):
                return {'error': f'U, V, D must be lists of length {L}'}
            U_m = {i + 1: _decode(U_raw[i], (1 << (i + 1), 2 * k, k)) for i in range(L)}
            V_m = {i + 1: _decode(V_raw[i], (1 << (i + 1), 2 * k, k)) for i in range(L)}
            D_m = {i + 1: _decode(D_raw[i], (1 << (i + 1), 2 * k, 2 * k)) for i in range(L)}
            B = expand_hss(HSSFactors(L=L, k=k, D0=D0, U=U_m, V=V_m, D=D_m))
            err = float(np.sum((A - B) ** 2))
            lb = float(inst['lb_frob2'])
            return {'err_frob2': err, 'lb_frob2': lb, 'log10_excess': log10_excess(err, lb, cap=ERROR_CAP)}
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
