#!/usr/bin/env python3
"""Weak human reference (r1/weak, 0-point anchor) for sfm-query-complexity v1: Weak-RandLocal.

Self-contained solver speaking the stdin/stdout JSON-lines value-oracle protocol:
  1. Evaluates empty set and full ground set V.
  2. Performs a fixed 1*n multi-density random subset exploration (p in {0.20, 0.35, 0.50, 0.65, 0.80}).
  3. Runs greedy 1-opt coordinate descent with random restarts until the query budget is exhausted.
"""
from __future__ import annotations

import base64
import json
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np


def _pack_masks_b64(masks: np.ndarray) -> str:
    arr = np.asarray(masks, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr[None, :]
    packed = np.packbits(arr, axis=-1, bitorder='little')
    return base64.b64encode(np.ascontiguousarray(packed, dtype=np.uint8).tobytes()).decode('ascii')


def main() -> None:
    line = sys.stdin.readline()
    if not line:
        return
    init = json.loads(line)
    if init.get('op') != 'init':
        raise ValueError(f'expected init, got {init.get("op")!r}')
    n = int(init['n'])
    budget = int(init['budget'])
    used = 0
    best_val = float('inf')
    best_mask = np.zeros(n, dtype=np.bool_)

    def eval_batch(masks: np.ndarray) -> np.ndarray:
        nonlocal used, best_val, best_mask
        M = np.asarray(masks, dtype=np.bool_)
        if M.ndim == 1:
            M = M[None, :]
        b = M.shape[0]
        if b == 0:
            return np.zeros(0, dtype=np.float64)
        if used + b > budget:
            raise RuntimeError(f'budget exceeded: {used} + {b} > {budget}')
        sys.stdout.write(json.dumps({
            'op': 'eval_bits',
            'count': b,
            'bits_b64': _pack_masks_b64(M),
        }) + '\n')
        sys.stdout.flush()
        rep_line = sys.stdin.readline()
        if not rep_line:
            raise EOFError('oracle closed connection')
        rep = json.loads(rep_line)
        if 'error' in rep:
            raise RuntimeError(f'oracle error: {rep["error"]}')
        vals = np.asarray(rep['values'], dtype=np.float64)
        used += b
        j = int(np.argmin(vals))
        if float(vals[j]) < best_val:
            best_val = float(vals[j])
            best_mask = M[j].copy()
        return vals

    def eval_one(mask: np.ndarray) -> float:
        return float(eval_batch(mask[None, :])[0])

    rng = np.random.default_rng(101 + n * 17 + budget * 3)

    if budget >= 2:
        eval_batch(np.vstack([np.zeros(n, dtype=np.bool_), np.ones(n, dtype=np.bool_)]))
    elif budget == 1:
        eval_one(np.zeros(n, dtype=np.bool_))

    n_rand = min(n, budget - used)
    probs = (0.20, 0.35, 0.50, 0.65, 0.80)
    if n_rand > 0:
        P = np.asarray([rng.random(n) < probs[k % 5] for k in range(n_rand)], dtype=np.bool_)
        eval_batch(P)

    cur = best_mask.copy()
    cur_val = best_val
    while used < budget:
        improved = False
        for i in rng.permutation(n):
            if used >= budget:
                break
            cand = cur.copy()
            cand[i] = not cand[i]
            val = eval_one(cand)
            if val < cur_val - 1e-12:
                cur, cur_val = cand, val
                improved = True
        if not improved and used < budget:
            cur = rng.random(n) < float(rng.uniform(0.25, 0.75))
            cur_val = eval_one(cur)

    subset = [int(i) for i in np.flatnonzero(best_mask)]
    sys.stdout.write(json.dumps({'op': 'result', 'subset': subset}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
