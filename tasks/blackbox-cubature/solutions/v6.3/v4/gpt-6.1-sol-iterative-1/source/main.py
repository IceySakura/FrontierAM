import json
import sys
import time

import numpy as np
from folds2d import integrate_2d
from steps import estimate_steps

checkpoint_handler = None
result_handler = None
TIME_BUDGET = 24.
_dimension = 0
_budget = 2048
_used = 0


def checkpoint(estimate):
    if np.isfinite(estimate):
        if checkpoint_handler is not None:
            checkpoint_handler(float(estimate))
        else:
            print(json.dumps({"type": "checkpoint", "estimate": float(estimate)}), flush=True)


def query(x):
    global _used
    x = np.asarray(x, dtype=float)
    if (x.ndim != 2 or x.shape[1] != _dimension or len(x)+_used > _budget or
        not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1)):
        raise ValueError("invalid internal query")
    out = []
    for start in range(0, len(x), 512):
        chunk = x[start:start+512]
        _used += len(chunk)
        print(json.dumps({"type": "query", "points": chunk.tolist()}), flush=True)
        response = json.loads(sys.stdin.readline())
        if len(response["values"]) != len(chunk):
            raise ValueError("invalid oracle response")
        out.extend(response["values"])
    return np.asarray(out)


def main():
    global _dimension, _budget, _used
    init = json.loads(sys.stdin.readline())
    start_time = time.monotonic()
    d, budget, seed = int(init["dimension"]), int(init["budget"]), int(init["seed"])
    _dimension, _budget, _used = d, budget, 0
    if d == 2:
        estimate, _ = integrate_2d(query, budget, deadline=start_time+TIME_BUDGET,
                                    checkpoint=checkpoint, efficient=True)
    else:
        estimate, _ = estimate_steps(query, d, budget, seed, deadline=start_time+TIME_BUDGET,
                                      checkpoint=checkpoint)
    if not np.isfinite(estimate):
        estimate = 0.
    if result_handler is not None:
        result_handler(float(estimate))
    else:
        print(json.dumps({"type": "result", "estimate": float(estimate)}), flush=True)


if __name__ == "__main__":
    main()
