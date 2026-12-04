"""Budget-instantiated windowed defect coarsening."""
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from defect import coarsen_bound, finish_bound, sided_round, window_minor
from solve import Oracle, ray


def worst(n, width, cap):
    a, b = divmod(n, width)
    def cost(k):
        if not k:
            return 0
        # For the tiny experimental windows, full tabulation is also a
        # worst-case bound because all window-local values are memoized.
        return min((1 << k)-1-k, coarsen_bound(k) + finish_bound(k, cap))
    return n + a*cost(width) + cost(b) + 1


def window_only(o):
    n = o.n
    rng = random.Random(119697 + 23*n)
    # Choose the number of windows before making any queries. Subproblems run
    # to completion and no time-based or budget-based stop is used.
    cap = 4
    candidates = [k for k in range(1, min(16,n)+1) if worst(n,k,cap) <= o.budget]
    if not candidates:
        return
    p = max(candidates)
    # Seed the window order by singleton value; ties use a fixed random order.
    rng.shuffle(o.bits)
    singleton = o.eval(o.bits)
    order = [x for _, x in sorted(zip(singleton, o.bits))]
    o.bits.sort()  # Restore the protocol's coordinate-to-bit mapping.
    sides = [order[k:k+p] for k in range(0,n,p)]
    assembled, obj, parts, lo, D, gap = window_minor(o,sides,cap,rng)
    if os.environ.get("SFM_TRACE"):
        print(f"windows={len(sides)} p={p} cap={cap} blocks={len(parts)} "
              f"assembled={obj:.12g} defect={D} queries={o.used}",
              file=sys.stderr)


def solve(o):
    if "--empty-windows" in sys.argv:
        window_only(o)
        return
    n=o.n
    rng=random.Random(426799 + 31*n)
    # Seven values in a triple, three in a pair, one in a singleton.
    # This holds for either direction independently of the coarsening outcome.
    width=3
    ray_calls=16+1+2*((n+15)//16)
    directional_bound=(7*n+2)//3
    # Each complete round adds up to one assembled and one certificate
    # query per direction. Preselect the number before any oracle call.
    rounds=max(0,min(2,(o.budget-2*n-ray_calls)//(directional_bound+4)))
    if not rounds:
        window_only(o)
        return
    a=o.eval(o.bits)
    b=-o.eval([o.full ^ B for B in o.bits])
    w=a-b
    score=(a+b) / w.clip(min=1e-25)
    ray(o,score,16)
    initial=o.best
    if initial in (0,o.full):
        feasible=[(v,s) for s,v in o.cache.items() if n*.17<=s.bit_count()<=n*.83]
        if feasible:
            initial=min(feasible)[1]
    order=[o.bits[i] for i in score.argsort(kind="stable")]
    base=initial
    for k in range(rounds):
        d=[B for B in order if base & B]
        a=[B for B in order if not base & B]
        windows=lambda row: [row[j:j+width] for j in range(0,len(row),width)]
        minus,plus=sided_round(o,base,windows(d),windows(a),width,rng,certificate=True)
        if os.environ.get("SFM_TRACE"):
            print(f"round={k+1} center={o.cache[base]:.12g} "
                  f"add={plus[1]:.12g} drop={minus[1]:.12g} "
                  f"Dplus={plus[4]:.12g} Dminus={minus[4]:.12g} queries={o.used}",
                  file=sys.stderr)
        base=o.best


if __name__ == "__main__":
    oracle = Oracle()
    solve(oracle)
    oracle.done()
