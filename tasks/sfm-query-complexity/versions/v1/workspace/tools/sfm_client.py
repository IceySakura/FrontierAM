"""Wire-protocol helper for sfm-query-complexity v1 (stdin/stdout JSON lines).

NOTE: The grading container mounts ONLY `/workspace/submission` (NOT `/workspace/tools`).
If your submission uses this helper, copy `sfm_client.py` into `/workspace/submission/`.

Protocol (one process per instance):
  Host -> Candidate:
    {"op": "init", "id": str, "n": int, "budget": int, "time_limit_s": float}
  Candidate -> Host (any number of queries, total queried subsets <= budget):
    {"op": "eval", "sets": [[0, 3, 5], ...]}
        -> {"op": "values", "values": [float, ...]}
    {"op": "eval_bits", "count": b, "bits_b64": base64(uint8[b, ceil(n/8)] LSB-first)}
        -> {"op": "values", "values": [float, ...]}
  Candidate -> Host (final output, exactly once):
    {"op": "result", "subset": [int, ...]}
"""
from __future__ import annotations

import base64
import json
import sys

import numpy as np


def pack_masks_b64(masks: np.ndarray) -> str:
    """Pack a 1D (n,) or 2D (B, n) boolean array into LSB-first bitmask bytes (ceil(n/8) bytes/set)."""
    arr = np.asarray(masks, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f'expected 1D or 2D mask array, got shape {arr.shape}')
    packed = np.packbits(arr, axis=-1, bitorder='little')
    return base64.b64encode(np.ascontiguousarray(packed, dtype=np.uint8).tobytes()).decode('ascii')


def unpack_masks_b64(bits_b64: str, count: int, n: int) -> np.ndarray:
    """Unpack `count` LSB-first bitmasks of length `n` into a (count, n) bool array."""
    if count == 0:
        return np.zeros((0, n), dtype=np.bool_)
    nbytes = (n + 7) // 8
    raw = base64.b64decode(bits_b64.encode('ascii'))
    if len(raw) != count * nbytes:
        raise ValueError(f'byte length {len(raw)} != {count * nbytes}')
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(count, nbytes)
    return np.unpackbits(packed, axis=-1, bitorder='little')[:, :n].astype(np.bool_, copy=True)


class SFMOracleClient:
    def __init__(self, stdin=None, stdout=None):
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        line = self.stdin.readline()
        if not line:
            raise EOFError('no init message from oracle')
        msg = json.loads(line)
        if msg.get('op') != 'init':
            raise ValueError(f'expected init, got {msg.get("op")!r}')
        self.id: str = str(msg['id'])
        self.n: int = int(msg['n'])
        self.budget: int = int(msg['budget'])
        self.time_limit_s: float = float(msg.get('time_limit_s', 30.0))
        self.used: int = 0
        self.best_val: float = float('inf')
        self.best_mask: np.ndarray = np.zeros(self.n, dtype=np.bool_)

    def remaining(self) -> int:
        return self.budget - self.used

    def eval_sets(self, sets: list[list[int]]) -> np.ndarray:
        """Evaluate a list of subsets (each a list of distinct ints in 0..n-1) via `eval`."""
        count = len(sets)
        if count == 0:
            return np.zeros(0, dtype=np.float64)
        clean = [sorted(int(x) for x in s) for s in sets]
        self.stdout.write(json.dumps({'op': 'eval', 'sets': clean}) + '\n')
        self.stdout.flush()
        reply_line = self.stdin.readline()
        if not reply_line:
            raise EOFError('oracle closed connection')
        reply = json.loads(reply_line)
        if 'error' in reply:
            raise RuntimeError(f'oracle error: {reply["error"]}')
        vals = np.asarray(reply['values'], dtype=np.float64)
        if len(vals) != count:
            raise RuntimeError(f'expected {count} values, got {len(vals)}')
        self.used += count
        j = int(np.argmin(vals))
        if float(vals[j]) < self.best_val:
            self.best_val = float(vals[j])
            m = np.zeros(self.n, dtype=np.bool_)
            m[clean[j]] = True
            self.best_mask = m
        return vals

    def eval_masks(self, masks: np.ndarray) -> np.ndarray:
        """Evaluate a 1D (n,) or 2D (B, n) boolean array via fast compact `eval_bits`."""
        M = np.asarray(masks, dtype=np.bool_)
        squeeze = M.ndim == 1
        if squeeze:
            M = M[None, :]
        if M.ndim != 2 or M.shape[1] != self.n:
            raise ValueError(f'expected (B, {self.n}), got {M.shape}')
        count = M.shape[0]
        if count == 0:
            return np.zeros(0, dtype=np.float64)
        self.stdout.write(json.dumps({
            'op': 'eval_bits',
            'count': count,
            'bits_b64': pack_masks_b64(M),
        }) + '\n')
        self.stdout.flush()
        reply_line = self.stdin.readline()
        if not reply_line:
            raise EOFError('oracle closed connection')
        reply = json.loads(reply_line)
        if 'error' in reply:
            raise RuntimeError(f'oracle error: {reply["error"]}')
        vals = np.asarray(reply['values'], dtype=np.float64)
        if len(vals) != count:
            raise RuntimeError(f'expected {count} values, got {len(vals)}')
        self.used += count
        j = int(np.argmin(vals))
        if float(vals[j]) < self.best_val:
            self.best_val = float(vals[j])
            self.best_mask = M[j].copy()
        return vals[0] if squeeze else vals

    def eval_one(self, mask: np.ndarray) -> float:
        return float(self.eval_masks(mask))

    def submit(self, subset_or_mask: list[int] | np.ndarray) -> None:
        if isinstance(subset_or_mask, np.ndarray):
            arr = np.asarray(subset_or_mask)
            if arr.dtype == np.bool_ and arr.shape == (self.n,):
                subset = [int(i) for i in np.flatnonzero(arr)]
            else:
                subset = sorted({int(x) for x in arr.tolist()})
        else:
            subset = sorted(int(x) for x in subset_or_mask)
        self.stdout.write(json.dumps({'op': 'result', 'subset': subset}) + '\n')
        self.stdout.flush()
