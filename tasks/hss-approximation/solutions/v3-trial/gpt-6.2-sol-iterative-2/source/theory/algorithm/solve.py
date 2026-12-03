"""Run the checkpoint acquisition algorithm within the advertised budget."""

import os

import numpy as np

from bundled import acquire_bundled, budgeted_schedule, full_schedule, query_count
from coarse import acquire, checkpoint_depths, greedy, pack, width
from hss_client import HSSOracleClient
from rounding import compress


def schedule(L, k, q):
    g = max(1, (L.bit_length()-1)//2)
    target = checkpoint_depths(L, g, enlarged_leaves=True)
    p = k*g
    scale = 1 << 175
    if 12*(1+scale*L)*g <= 512*(k+1)*(g+scale*len(target)):
        target, p = list(range(1,L+1)), k
    if (4*256*p+2*p)*len(target)+width(k,L,target,p) <= q:
        return target, p, 256*p
    candidates = []
    for p in range(k,0,-1):
        for h in range(1, L+1):
            for big in (False, True):
                levels = checkpoint_depths(L, h, enlarged_leaves=big)
                r = width(k,L,levels,p)
                s = min(256*p, (q-2*p*len(levels)-r)//(4*len(levels)))
                if s >= 1:
                    candidates.append((min(p,s), p, s, -r, -len(levels), levels))
    if not candidates:
        return None, k, 0
    _, p, s, _, _, levels = max(candidates)
    return levels, p, s


def main():
    o = HSSOracleClient()
    n, L, k, q = o.N, o.L, o.k, o.budget
    rng = np.random.default_rng(69131 + 997*n + 11*k + q)
    thin = os.getenv("HSS_THEORY_THIN") == "1"
    exact = full_schedule(L,k,thin)
    h = exact[0]
    scale = 1 << 175
    binary_factor = 12*(1+scale*L)
    bundled_factor = (1<<15)*(k+1)*(1+scale)**2*(1+h)
    if not thin and binary_factor <= bundled_factor and (1026*L+2)*k <= q:
        estimate = acquire(o,list(range(1,L+1)),k,256*k,rng)
        o.submit(*greedy(estimate,L,k))
        return
    bundle = exact if query_count(L,k,*exact) <= q else budgeted_schedule(L,k,q)
    if bundle is not None:
        estimate = acquire_bundled(o,*bundle,rng)
        o.submit(*compress(estimate,L,k))
        return
    levels, p, s = schedule(L,k,q)
    if s:
        estimate = acquire(o, levels, p, s, rng)
        if p == k and len(levels) == L:
            o.submit(*greedy(estimate,L,k))
        else:
            o.submit(*compress(estimate,L,k))
    else:
        b = 2*k
        sketch = np.tile(np.eye(b), (1 << L, 1))
        diag = (o.matvec(sketch).reshape(1<<L,b,b)
                if q >= b else np.zeros((1<<L,b,b)))
        frame = [None]+[np.broadcast_to(np.eye(b,k),(1<<d,b,k)) for d in range(1,L+1)]
        c = [None]+[np.zeros((1<<d,k,k)) for d in range(1,L+1)]
        o.submit(*pack(frame,frame,c,diag))


if __name__ == '__main__':
    main()
