"""Host-side oracle for the blackbox-cubature v4 samples during development (BlackboxCubatureV4.dev_service).

The workspace has the samples' IDs, dimensions, seeds and exact integrals (samples/samples.json) but not their
functions: those stay here (versions/v4/data/private/samples.json, the v4 oracle), so the function class never enters
the workspace as formulas. The development container reaches this service through a Unix socket mounted at
/run/cubature-samples/oracle.sock (workspace tools/oracle_client.py, tools/local_eval.py).

Requests and replies are JSON lines; one connection may send any number of requests:
    {"instance": ID, "points": [[...], ...]}  ->  {"values": [...]}     (at most 4096 rows in [0, 1]^d)
    {"list": true}                            ->  {"instances": [{"id", "dimension", "used", "cap"}, ...]}
Errors reply {"error": message}. CAP limits the points answered per sample over the whole attempt (default 2^18, so a
sample cannot be mapped out by brute force); the local evaluator enforces the formal per-run limits itself.

Usage: cubature_v4_samples.py SOCKET_DIR [CAP]   (prints "ready" once listening)
"""
from __future__ import annotations

import importlib.util
import json
import os
import socketserver
import sys
import threading
from pathlib import Path

import numpy as np

VERSIONS = Path(__file__).resolve().parents[2] / 'tasks/blackbox-cubature/versions'
DATA = VERSIONS / os.environ.get('FRONTIERAM_CUBATURE_VERSION', 'v4') / 'data/private'
_spec = importlib.util.spec_from_file_location('cubature_v4_oracle', DATA / 'grader/oracle.py')
oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracle)
MAX_ROWS = 4096


def main():
    directory = Path(sys.argv[1])
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 2 ** 18
    instances = {c['case_id']: c for c in json.loads((DATA / 'samples.json').read_text())['cases']}
    used, lock = {k: 0 for k in instances}, threading.Lock()

    def answer(request: dict) -> dict:
        if request.get('list'):
            return {'instances': [{'id': k, 'dimension': v['dimension'], 'used': used[k], 'cap': cap}
                                  for k, v in instances.items()]}
        name = request.get('instance')
        if name not in instances:
            return {'error': f'unknown instance {name!r}'}
        d = instances[name]['dimension']
        try:
            points = np.asarray(request.get('points'), dtype=float)
        except (TypeError, ValueError):
            return {'error': 'points must be a list of numeric rows'}
        if points.ndim != 2 or points.shape[1] != d or not 0 < len(points) <= MAX_ROWS:
            return {'error': f'expected 1 to {MAX_ROWS} rows of {d} coordinates'}
        if not np.all(np.isfinite(points)) or np.any(points < 0) or np.any(points > 1):
            return {'error': 'coordinates must be finite and in [0, 1]'}
        with lock:
            if used[name] + len(points) > cap:
                return {'error': f'query cap reached: {used[name]} of {cap} points used on {name} in this attempt'}
            used[name] += len(points)
        return {'values': np.asarray(oracle.values(instances[name], points), dtype=float).tolist()}

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                if not line.strip():
                    continue
                try:
                    reply = answer(json.loads(line))
                except Exception as exc:  # malformed request: report it, keep serving
                    reply = {'error': f'{type(exc).__name__}: {exc}'}
                self.wfile.write((json.dumps(reply) + '\n').encode())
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
