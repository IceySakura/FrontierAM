"""Small two-sided coalition search after single-flip refinement."""

import numpy as np

from chains import minnorm
from sketch import cut


def pair_moves(o, rng, s, delta, allowance):
    if allowance < 24 or s in (0, o.full):
        return
    sign = o.as_bool(s)
    sides = [np.flatnonzero((sign == b) & np.isfinite(delta)) for b in (True, False)]
    sides.sort(key=lambda ids: np.min(delta[ids], initial=np.inf))
    first = o.used
    for I in sides:
        remaining = min(o.left, allowance - (o.used-first))
        k = min(len(I), 24, int(np.sqrt(1.05 * remaining)))
        if k < 4:
            continue
        ids = I[np.argsort(delta[I], kind="stable")[:k]]
        keys = [o.bits[i] for i in ids]
        y = delta[ids]
        ii,jj = np.tril_indices(k,-1)
        v = o.eval([s ^ keys[i] ^ keys[j] for i,j in zip(ii,jj)])
        if not np.isfinite(v).all():
            break
        W = np.zeros((k,k))
        W[ii,jj] = np.maximum(0., (o.cache[s] + y[ii] + y[jj] - v) * .5)
        W += W.T
        options = []
        for m in (.9, 1.0, 1.4, 2.2):
            A = m * W
            pick = cut(A, y - A.sum(axis=1))
            options.append(s ^ sum(bit for bit, chosen in zip(keys,pick) if chosen))
        o.eval(options, limit=min(o.left, allowance - (o.used-first)))
        if o.best != s:
            return
    remaining = min(o.left, allowance - (o.used-first))
    if remaining >= 35 and o.best == s:
        I = np.flatnonzero(np.isfinite(delta))
        k = min(len(I), o.n//3, remaining//5)
        if k >= 6:
            ids = I[np.argsort(delta[I], kind="stable")[:k]]
            blocks = [o.bits[i] for i in ids]
            ix = np.where(sign[ids], -delta[ids], delta[ids])
            minnorm(o, rng, remaining, blocks=blocks,
                    starts=ix, rounds=5, base=s & ~sum(blocks))
