#!/usr/bin/env python3
"""Compare recursive schedules on the same uncomposed root hierarchy."""
import math
import os
from dataclasses import replace
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy.sparse as sp

from solve import Matrix, Sweep, assess, canon, cf_order, count_work, probe, root_hierarchy


def root_bound(levels, sched):
    """The one-edge certificate, evaluated in floating point for illustration."""
    b = 1.
    for t, s in zip(reversed(levels), reversed(sched)):
        fa = np.flatnonzero(t.cf < 0)
        ca = np.flatnonzero(t.cf >= 0)
        ca = ca[np.argsort(t.cf[ca])]
        q = []
        for i in fa:
            a, bptr = t.p.indptr[i:i+2]
            weight = (t.m.sums[i] if a == bptr else
                      -float(t.m.a[i, ca[t.p.indices[a]]]))
            q.append(weight / t.m.d[i])
        qmin = min(q)
        ff = t.m.a[fa, :][:, fa]
        theta = max(np.asarray(abs(ff).sum(axis=1)).ravel()/t.m.d[fa]-1.)
        tau = 1. + (1.+theta)/qmin
        eta = b if s.gamma == 1 else b*(2.-b)
        b = eta / (tau + eta*(1.+theta**2/qmin))
    return -math.log10(b)


def run(path):
    with np.load(path, allow_pickle=False) as data:
        a = sp.csr_matrix((data["A_data"], data["A_indices"], data["A_indptr"]),
                          shape=tuple(data["A_shape"]))
        cap = float(data["gamma_max"])
    m = Matrix(canon(a))
    levels = root_hierarchy(m, 1)
    if not levels:
        print(f"{path.stem}: no valid uncomposed root sequence")
        return
    x = probe(m, 334)
    for label, pattern in (("V", (1,)), ("periodic", (1, 2, 2, 2))):
        s = tuple(Sweep(gamma=pattern[i%len(pattern)]) for i in range(len(levels)))
        w = count_work(levels, s)/m.m
        e = assess(levels, s, x, 100)
        bound = root_bound(levels, s)
        status = "within cap" if w <= cap else "diagnostic above cap"
        print(f"{path.stem:22s} {label:8s} L={len(levels):2d} "
              f"work={w:7.3f} log10(kappa)={e:.4f} log10(K_bound)={bound:.4f} {status}")
    f_first = [replace(t, perm=cf_order(t.m, t.cf, 1)) for t in levels]
    s = (Sweep(),)*len(levels)
    print(f"{path.stem:22s} F-first  L={len(levels):2d} "
          f"work={count_work(levels,s)/m.m:7.3f} log10(kappa)={assess(f_first,s,x,100):.4f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(Path(p))
