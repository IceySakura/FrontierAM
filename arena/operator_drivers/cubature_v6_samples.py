"""Host-only v6 sample oracle. Usage: cubature_v6_samples.py SOCKET_DIR [CAP]."""
from __future__ import annotations

import importlib.util
import json
import socketserver
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = ROOT / 'tasks/blackbox-cubature/versions/v6'
ORACLE = VERSION / 'data/private/grader/oracle.py'
POOLS = ROOT / 'var/raw/experiment-variants/blackbox-cubature-v6'
SAMPLES = POOLS / 'samples/cases.json'
MAX_ROWS = 4096


def serve(directory: Path, cap: int = 2**18) -> None:
    import numpy as np

    spec = importlib.util.spec_from_file_location('cubature_v6_oracle', ORACLE)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    instances = {c['case_id']: c for c in json.loads(SAMPLES.read_text())['cases']}
    used, lock = dict.fromkeys(instances, 0), threading.Lock()

    def answer(request: dict) -> dict:
        if request.get('list'):
            return {'instances': [{'id': k, 'dimension': v['dimension'], 'used': used[k], 'cap': cap}
                                  for k, v in instances.items()]}
        name = request.get('instance')
        if name not in instances:
            return {'error': 'unknown sample'}
        case = instances[name]
        d = case['dimension']
        points = np.asarray(request.get('points'), dtype=float)
        if points.ndim != 2 or points.shape[1] != d or not 0 < len(points) <= MAX_ROWS:
            return {'error': f'expected 1 to {MAX_ROWS} rows of {d} coordinates'}
        if not np.all(np.isfinite(points)) or np.any(points < 0) or np.any(points > 1):
            return {'error': 'coordinates must be finite and in [0, 1]'}
        with lock:
            if used[name] + len(points) > cap:
                return {'error': f'query cap reached: {used[name]} of {cap} points used on {name}'}
            used[name] += len(points)
        # Match the formal driver's pointwise evaluation, including floating-point summation order.
        return {'values': [oracle.value_and_exact(case, p)[0] for p in points]}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                if not line.strip():
                    continue
                try:
                    reply = answer(json.loads(line))
                except (ValueError, TypeError, AttributeError, OverflowError):
                    reply = {'error': 'invalid sample request'}
                self.wfile.write((json.dumps(reply, allow_nan=False) + '\n').encode())

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    path = directory / 'oracle.sock'
    with Server(str(path), Handler) as server:
        path.chmod(0o666)
        print('ready', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    serve(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2**18)
