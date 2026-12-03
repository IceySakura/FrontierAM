"""Greedy chain minimizers and composition of their bases."""
import numpy as np


def affine_minimum(B):
    m = B.shape[1]
    if m == 1:
        return np.ones(1)
    v = np.linalg.lstsq(B[:, :-1] - B[:, [-1]], -B[:, -1], rcond=1e-12)[0]
    return np.r_[v, 1.0 - v.sum()]


def update_base(V, w, v):
    if V.shape[1] == 0:
        return v[:, None], np.ones(1)
    S = np.c_[V, v]
    w = np.r_[w, 0.0]
    for _ in range(S.shape[1]):
        z = affine_minimum(S)
        if z.min() >= -1e-11:
            w = np.maximum(z, 0)
            w /= w.sum()
            active = w > 1e-12
            return S[:, active], w[active] / w[active].sum()
        I = z < -1e-11
        beta = np.min(w[I] / (w[I] - z[I]))
        w = w + beta * (z - w)
        active = w > 1e-12
        S, w = S[:, active], w[active]
    return S, w / w.sum()


def prefixes(order, blocks, start=0):
    p = [start]
    for i in order:
        p.append(p[-1] | blocks[i])
    return p


def chain(o, order, blocks=None, start=0):
    if blocks is None:
        blocks = o.bits
    p = prefixes(order, blocks, start)
    f = o.eval(p)
    if np.any(~np.isfinite(f)):
        return None
    v = np.empty(len(order))
    v[order] = np.diff(f)
    return v


def minnorm(o, rng, allowance, blocks=None, starts=None, sign_weights=None, rounds=60,
            base=0, trace=None):
    """Cacheable greedy LP at each Wolfe step, with greedy threshold recovery."""
    if blocks is None:
        blocks = o.bits
    if sign_weights is None:
        sign_weights = np.ones(len(blocks))
    rootn = len(blocks)
    V, w, y = np.zeros((rootn, 0)), np.ones(0), np.zeros(rootn)
    first = o.used
    prev = None
    for it in range(rounds):
        left = min(o.left, allowance - (o.used - first))
        if it == 0 and starts is not None:
            score = starts
        elif it == 0:
            score = rng.random(rootn)
        else:
            score = y / sign_weights
        order = np.argsort(score, kind="stable")
        if prev is not None and np.array_equal(order, prev):
            break
        if left < rootn:
            break
        prev = order
        v = chain(o, order, blocks=blocks, start=base)
        if v is None:
            break
        if trace is not None:
            trace.append((order.copy(), v.copy()))
        v = v / sign_weights
        if len(w) and y @ (y - v) <= 1e-13 * max(1e-100, y @ y):
            break
        V, w = update_base(V, w, v)
        y = V @ w
        z = np.argsort(y, kind="stable")
        g = base | sum(blocks[i] for i in range(rootn) if y[i] < 0)
        near_zero = 10 * np.finfo(float).eps * max(1e-100, np.max(np.abs(y)))
        # Check the signs before paying for another complete chain.
        extra = []
        for k in (0, -1, 1, -3, 3):
            j = max(0, min(rootn, np.searchsorted(y[z], -near_zero) + k))
            extra.append(base | sum(blocks[i] for i in z[:j]))
        o.eval([g] + extra, limit=min(6, allowance - (o.used - first)))
        if (base == 0 and o.full == sum(blocks) and
                o.best_val - np.minimum(y * sign_weights, 0).sum()
                <= max(1e-100, abs(o.best_val), np.abs(v).sum()) * 5e-11):
            break
    return V, w, y
