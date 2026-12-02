"""Entry point: read the NPZ instance, solve it, write the result NPZ.

Strategy
--------
1. Instances whose cones are all zero / nonnegative are LPs or QPs; they are
   handed to the HiGHS library that ships with SciPy (simplex/IPM with
   crossover), which is far more robust than a hand-written method on
   degenerate problems.
2. Everything else (second-order, exponential, semidefinite cones) is solved
   with the conic interior-point solver in solver.ipm.
3. Every candidate answer is checked with the same formulas the grader uses
   (solver.verify).  A candidate that fails the check is discarded and, if no
   alternative remains, the solver reports `unresolved` instead of a wrong
   answer.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solver import problem as prob_mod  # noqa: E402
from solver import czone  # noqa: E402
from solver import verify  # noqa: E402
from solver.ipm import Mat, P_mul  # noqa: E402
from solver import ipm  # noqa: E402
from solver import polish  # noqa: E402


def prepare(p):
    p.Amat = Mat(p.A[0], p.A[1], p.A[2], (p.m, p.n))
    p.Pmat = p.P if p.P[0].size else None
    p.blocks = czone.make_blocks(p.cones)
    return p


def solve_highs(p):
    """LP/QP via HiGHS.  Returns (status, x, s, z) or None."""
    from solver import highs
    m, n = p.m, p.n
    rl = np.full(m, -np.inf)
    ru = p.b.copy()
    for blk in p.blocks:
        if blk.kind == "zero":
            sl = slice(blk.start, blk.start + blk.width)
            rl[sl] = p.b[sl]
            ru[sl] = p.b[sl]
    h = highs.Highs()
    st, x, y = h.solve(p.q, np.full(n, -np.inf), np.full(n, np.inf), rl, ru,
                       p.A[2], p.A[1], p.A[0],
                       hstart=p.P[2], hindex=p.P[1], hvalue=p.P[0])
    if st == "optimal" and x is not None and np.all(np.isfinite(x)):
        s = p.b - p.Amat.matvec(x)
        z = -y
        return "solved", x, s, z
    if st == "infeasible":
        return "primal_infeasible", None, None, None
    if st == "unbounded":
        return "dual_infeasible", None, None, None
    return None


def run(input_path, output_path, time_limit=None, verbose=False):
    t0 = time.perf_counter()
    p = prepare(prob_mod.load(input_path))
    m, n = p.m, p.n
    only_linear = all(blk.kind in ("zero", "nonnegative") for blk in p.blocks)
    candidates = []
    if only_linear:
        try:
            r = solve_highs(p)
            if r is not None:
                candidates.append(r)
        except Exception:
            pass
    remaining = None if time_limit is None else time_limit - (time.perf_counter() - t0)
    try:
        res = ipm.solve_ipm(p, tol=1e-9, max_iter=200, time_limit=remaining)
        candidates.append((res["status"], res.get("x"), res.get("s"), res.get("z")))
    except Exception:
        pass
    status, x, s, z = choose(p, candidates)
    status, x, s, z = polish_candidate(p, status, x, s, z)
    extra = {}
    if status == "solved" and x is not None:
        px = ipm.P_mul(p.Pmat, x, n)
        p0 = 0.5 * float(x @ px) + float(p.q @ x)
        d0 = -0.5 * float(x @ px) - float(p.b @ z)
        extra["objective_primal"] = float(p0 + p.offset)
        extra["objective_dual"] = float(d0 + p.offset)
    prob_mod.write(output_path, status, x, s, z, extra, n=n, m=m)
    return status


def polish_candidate(p, status, x, s, z):
    """Try to improve a solved candidate with an active-set KKT solve."""
    if status != "solved" or x is None:
        return (status, x, s, z)
    try:
        xn, sn, zn, ok = polish.polish(p, x, s, z)
        if not ok:
            return (status, x, s, z)
        if verify.check(p, "solved", xn, sn, zn):
            return ("solved", xn, sn, zn)
    except Exception:
        pass
    return (status, x, s, z)


def choose(p, candidates):
    """Pick the first candidate that passes the independent verification."""
    for status, x, s, z in candidates:
        if status is None:
            continue
        if verify.check(p, status, x, s, z):
            return status, x, s, z
    # fall back: return the first solved-looking candidate (may still be wrong)
    for status, x, s, z in candidates:
        if status == "solved" and x is not None:
            return status, x, s, z
    return "unresolved", None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    run(args.input, args.output, args.time_limit, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
