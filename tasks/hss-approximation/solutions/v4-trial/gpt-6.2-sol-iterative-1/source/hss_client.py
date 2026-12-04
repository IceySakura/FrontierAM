"""Wire-protocol helper for hss-approximation v4 (stdin/stdout JSON lines with base64 little-endian float64 arrays).

Protocol (one process per instance):
  Host -> Candidate:
    {"op": "init", "id": str, "N": int, "L": int, "k": int, "budget": int, "time_limit_s": float}
  Candidate -> Host (any number of queries, total columns <= budget):
    {"op": "matvec",  "cols": s, "data_b64": base64(float64[N, s] C-order)} -> {"op": "values", "data_b64": base64(float64[N, s])}
    {"op": "rmatvec", "cols": s, "data_b64": base64(float64[N, s] C-order)} -> {"op": "values", "data_b64": base64(float64[N, s])}
  Candidate -> Host (final output, exactly once):
    {"op": "result",
     "D0": b64(float64[2k, 2k]),
     "U":  [b64(float64[2^ell, 2k, k])   for ell = 1..L],
     "V":  [b64(float64[2^ell, 2k, k])   for ell = 1..L],
     "D":  [b64(float64[2^ell, 2k, 2k])  for ell = 1..L]}
"""
from __future__ import annotations

import base64
import json
import sys

import numpy as np


def encode_array(arr: np.ndarray) -> str:
    buf = np.ascontiguousarray(arr, dtype='<f8').tobytes()
    return base64.b64encode(buf).decode('ascii')


def decode_array(b64: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(b64.encode('ascii'))
    expected = int(np.prod(shape)) * 8
    if len(raw) != expected:
        raise ValueError(f'byte length {len(raw)} does not match shape {shape} ({expected} bytes)')
    return np.frombuffer(raw, dtype='<f8').reshape(shape).copy()


class HSSOracleClient:
    def __init__(self, stdin=None, stdout=None):
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        line = self.stdin.readline()
        if not line:
            raise EOFError('no init message from oracle')
        msg = json.loads(line)
        if msg.get('op') != 'init':
            raise ValueError(f'expected init, got {msg.get("op")!r}')
        self.id: str = msg['id']
        self.N: int = int(msg['N'])
        self.L: int = int(msg['L'])
        self.k: int = int(msg['k'])
        self.budget: int = int(msg['budget'])
        self.time_limit_s: float = float(msg.get('time_limit_s', 30.0))
        self.used: int = 0

    def remaining(self) -> int:
        return self.budget - self.used

    def _query(self, op: str, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        squeeze = X.ndim == 1
        if squeeze:
            X = X[:, None]
        if X.ndim != 2 or X.shape[0] != self.N:
            raise ValueError(f'expected ({self.N}, cols), got {X.shape}')
        cols = X.shape[1]
        if cols == 0:
            return np.zeros((self.N, 0), dtype=np.float64)
        if cols > self.remaining():
            raise ValueError(f"{op} requests {cols} columns with {self.remaining()} remaining")
        if not np.isfinite(X).all():
            raise ValueError(f"{op} test contains a non-finite entry")
        self.stdout.write(json.dumps({'op': op, 'cols': cols, 'data_b64': encode_array(X)}) + '\n')
        self.stdout.flush()
        reply_line = self.stdin.readline()
        if not reply_line:
            raise EOFError('oracle closed connection')
        reply = json.loads(reply_line)
        if 'error' in reply:
            raise RuntimeError(f'oracle error: {reply["error"]}')
        if reply.get('op') != 'values':
            raise ValueError(f'expected values, got {reply.get("op")!r}')
        self.used += cols
        out = decode_array(reply['data_b64'], (self.N, cols))
        return out[:, 0] if squeeze else out

    def matvec(self, X: np.ndarray) -> np.ndarray:
        return self._query('matvec', X)

    def rmatvec(self, Y: np.ndarray) -> np.ndarray:
        return self._query('rmatvec', Y)

    def submit(
        self,
        D0: np.ndarray,
        U: dict[int, np.ndarray] | list[np.ndarray],
        V: dict[int, np.ndarray] | list[np.ndarray],
        D: dict[int, np.ndarray] | list[np.ndarray],
    ) -> None:
        def _seq(x):
            return [x[ell] for ell in range(1, self.L + 1)] if isinstance(x, dict) else list(x)

        payload = {
            'op': 'result',
            'D0': encode_array(D0),
            'U': [encode_array(a) for a in _seq(U)],
            'V': [encode_array(a) for a in _seq(V)],
            'D': [encode_array(a) for a in _seq(D)],
        }
        self.stdout.write(json.dumps(payload) + '\n')
        self.stdout.flush()
