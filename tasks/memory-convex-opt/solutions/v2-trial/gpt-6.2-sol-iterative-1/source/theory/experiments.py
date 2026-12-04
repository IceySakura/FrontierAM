"""Stratification diagnostic using the task's local hinge sample oracle.

Pass the chosen center as a .npy vector. This is a development experiment,
not an optimizer module and not imported by either solver.
"""
from __future__ import annotations

import argparse
import base64
import sys

import numpy as np

sys.path.insert(0, "/workspace/tools")
from local_eval import _rpc


def evaluate(iid, x):
    res = _rpc({"op": "oracle", "instance": iid,
                "x_b64": base64.b64encode(np.ascontiguousarray(x, dtype="<f8")).decode()})
    return np.frombuffer(base64.b64decode(res["g_b64"]), dtype="<f8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("center")
    p.add_argument("--instance", default="sam-hing-d64T450-t00")
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--grid", nargs="+", type=int, default=[1, 2, 4, 8])
    args = p.parse_args()
    y = np.load(args.center)
    rng = np.random.default_rng(24092)
    V = rng.uniform(-1., 1., size=(2, y.size)) / np.ceil(np.sqrt(y.size))
    delta = .15
    assert np.linalg.norm(y) + delta*np.linalg.norm(V, axis=1).sum() <= 1
    for q in args.grid:
        grid = np.array([(i,j) for i in range(q) for j in range(q)])
        data = np.zeros((2, args.reps, len(y)))
        for r in range(args.reps):
            for strat in range(2):
                z = rng.uniform(size=grid.shape)
                if strat:
                    z = (grid + z)/q
                X = y[None,:] + delta * ((2*z-1) @ V)
                data[strat,r] = np.mean([evaluate(args.instance, x) for x in X], axis=0)
        var = data.var(axis=1, ddof=1).sum(axis=1)
        print(f"q={q:2d} n={len(grid):3d} iid={var[0]:.9g} strat={var[1]:.9g} "
              f"ratio={var[0]/var[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
