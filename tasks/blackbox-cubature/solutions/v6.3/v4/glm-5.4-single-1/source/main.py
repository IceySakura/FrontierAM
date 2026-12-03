"""JSON-lines driver: reads the init message, spends the budget, writes the estimate."""
import json
import sys
import time

import numpy as np


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init["seed"])
    out = sys.stdout
    used = 0
    values = []

    def query(points):
        """Evaluate the function at `points`, batching to respect the protocol limit."""
        nonlocal used
        points = np.atleast_2d(np.asarray(points, dtype=float))
        vals = []
        for start in range(0, len(points), 512):
            chunk = points[start:start + 512]
            out.write(json.dumps({"type": "query", "points": chunk.tolist()}) + "\n")
            out.flush()
            reply = json.loads(sys.stdin.readline())
            v = np.asarray(reply["values"], dtype=float)
            vals.append(v)
            values.extend(v.tolist())
            used += len(chunk)
        return np.concatenate(vals) if len(vals) > 1 else vals[0]

    from cubature import solve
    try:
        estimate = solve(d, budget, seed, query, deadline=time.monotonic() + 18.0)
    except Exception:
        # last-resort fallback: plain average of whatever values we obtained
        estimate = float(np.mean(values)) if values else 0.0
    if not np.isfinite(estimate):
        estimate = float(np.mean(values)) if values else 0.0
    out.write(json.dumps({"type": "result", "estimate": float(estimate)}) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
