"""Small, value-oracle quadratic models for pinned or contracted problems."""
from __future__ import annotations

import numpy as np


def source_component(capacity, source, sink):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    k = len(capacity)
    scale = np.max(capacity)
    if not scale:
        return np.arange(k) == source
    cap = np.rint(capacity * (1e8 / (scale * max(k,1)))).astype(np.int64)
    cap = csr_matrix(cap)
    result = maximum_flow(cap, source, sink)
    residual = (cap - result.flow).toarray()
    stack = [source]
    seen = np.zeros(k, dtype=bool)
    seen[source] = True
    for i in stack:
        for j in np.flatnonzero((residual[i] > 0) & ~seen):
            seen[j] = True
            stack.append(int(j))
    return seen


def graph_minimum(linear, edges):
    """Minimize linear*x + sum_{i<j} edges[i,j]*abs(x[i]-x[j])."""
    k = len(linear)
    capacity = np.zeros((k+2, k+2))
    capacity[:k,:k] = edges
    capacity[k,:k] = np.maximum(-linear, 0)
    capacity[:k,k+1] = np.maximum(linear, 0)
    return np.flatnonzero(source_component(capacity,k,k+1)[:k])


def reward_closure(cost, supports, reward):
    """Maximize total rewards of contained supports minus selected costs."""
    n = len(cost)
    m = len(supports)
    src, sink = n+m, n+m+1
    capacity = np.zeros((n+m+2,n+m+2))
    capacity[:n,sink] = np.maximum(cost,0.)
    capacity[src,:n] = np.maximum(-cost,0.)
    capacity[src,n:n+m] = reward
    large = 1.1*(float(np.sum(abs(cost)))+float(np.sum(reward)))+1e-200
    for j,S in enumerate(supports):
        capacity[n+j,S] = large
    return np.flatnonzero(source_component(capacity,src,sink)[:n])


def model_cost(o, base, units):
    return o.cost([base, *(base ^ u for u in units),
                   *(base ^ u ^ v for i,u in enumerate(units) for v in units[i+1:])])


def cut_model(o, base, units, shapes=(1.0,), tilt=()):
    """Read a quadratic model at `base`; group flips must have uniform membership.

    A quadratic submodular minor is determined by these observations. In other
    cases its cut model is only a proposal. The real oracle scores all proposals.
    """
    k = len(units)
    if k < 2:
        return
    masks = [base, *(base ^ u for u in units)]
    pairs = [(i,j) for i in range(k) for j in range(i+1,k)]
    masks.extend(base ^ units[i] ^ units[j] for i,j in pairs)
    if o.cost(masks) > o.left:
        return
    values = o.eval(masks)
    d = values[1:k+1] - values[0]
    sign = np.asarray([-1.0 if base & u else 1.0 for u in units])
    member = (1-sign)/2
    C = np.zeros((k,k))
    for (i,j),v in zip(pairs, values[k+1:]):
        w = max(0., -(v-values[0]-d[i]-d[j])*sign[i]*sign[j]/2)
        C[i,j] = C[j,i] = w
    all_units = sum(units)
    start = base & (o.full ^ all_units)
    s0 = sign * d
    centered = C @ (-sign)
    for shp in shapes:
        W = C*shp
        linear = s0 + centered*shp
        shifts = (0.0, *tilt) if shp == 1 else (0.0,)
        sizes = np.asarray([u.bit_count() for u in units], dtype=float)
        for t in shifts:
            loc = graph_minimum(linear + t*sizes, W)
            o.affordable([start | sum(units[i] for i in loc)])


def local_kernel(o, base, priority, spend, shapes=(1.0,)):
    if spend < 6 or not o.left:
        return
    order = np.argsort(priority,kind="stable")
    units = []
    cur = 0
    cap = min(o.left-6, spend)
    for i in order:
        u = o.bits[i]
        cost = o.cost([base ^ u, *(base ^ u ^ v for v in units)])
        if cost + cur > cap:
            break
        units.append(u)
        cur += cost
    cut_model(o,base,units,shapes)
