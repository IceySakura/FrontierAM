"""Primal rounding of the finite lower envelope from already measured bases."""

import numpy as np


def primal_candidates(o, bases, current_y, allowance):
    if len(bases) <= 1 or allowance < 6:
        return
    from scipy.optimize import linprog

    n = o.n
    raw = np.column_stack([v for _, v in bases])
    A = raw / max(1e-30, np.max(np.abs(raw)))
    coef = np.c_[A.T, -np.ones(A.shape[1])]
    ysign = o.as_mask(current_y < 0)
    estimates = []
    best = o.best
    sign = 1. - 2 * o.as_bool(best)
    sign_prior = 1. - 2 * o.as_bool(ysign)
    mag = max(1e-5, float(np.median(abs(A @ np.full(A.shape[1],1/A.shape[1])))))
    scale = max(.0005, min(.030, mag*.23))
    for mu, v in [(0., sign), (.65, sign), (1.9, sign), (1.1, sign_prior)]:
        R = linprog(np.r_[scale * mu * v, 1.], A_ub=coef, b_ub=np.zeros(A.shape[1]),
                    bounds=[(0.,1.)]*n+[(None,None)], method="highs-ds",
                    options={"time_limit": .45})
        if not R.success or not np.isfinite(R.x).all():
            continue
        x = np.clip(R.x[:-1], 0, 1)
        z = np.round(x, 8)
        cand = [o.as_mask(z >= t) for t in sorted(set(z) - {0.}, reverse=True)]
        if best not in (0, o.full):
            sure = o.as_mask(z >= .97)
            maybe = o.as_mask(z > .03)
            cand += [sure | (best & maybe), (sure | best) & maybe, cand[len(cand)//2] | sure] if cand else []
        fracs = np.flatnonzero((z > 0) & (z < 1))
        k = len(fracs)
        if 1 < k <= 11:
            pat = ((np.arange(1 << k)[:,None] >> np.arange(k)) & 1)
            values = A[z == 1].sum(axis=0)[None,:] + pat @ A[fracs]
            score = values.max(axis=1)
            base = o.as_mask(z==1)
            for idx in np.argsort(score, kind="stable")[:4]:
                cand.append(base | sum(o.bits[i] for i in fracs[pat[idx]>0]))
        estimates += cand
    # Keep duplicate proposals at no query cost, preserving the earliest order.
    o.eval(estimates, limit=allowance)
