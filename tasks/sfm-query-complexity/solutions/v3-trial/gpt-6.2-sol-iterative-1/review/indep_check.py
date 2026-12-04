"""Author's independent check of the sfm-query-complexity v3 trial theory. Re-implements PAIR / COARSEN / MINIMIZE
from the THEORY.md pseudocode (no candidate code) and checks, on the task's own instances and on synthetic exactly
decomposable submodular functions:
  (a) the deterministic certificate 0 <= f(X) - f* <= D_P(f) and the lower bound min_T E_P(T) - D_P(f) <= f*;
  (b) the exact-decomposition claim with e = 0 and the query count n + (n-1)(3 ceil(log2 n) + 2)."""
import itertools
import json
import math
import sys

import numpy as np

sys.path.insert(0, 'tasks/sfm-query-complexity/versions/v3/generation')
from sfm_core import SFMOracle  # noqa: E402


class Counter:
    def __init__(self, f, n):
        self.f, self.n, self.calls, self.cache = f, n, 0, {}

    def __call__(self, block):
        key = frozenset(block)
        if key in self.cache:
            return self.cache[key]
        self.calls += 1
        v = self.f(key)
        self.cache[key] = v
        return v


def pair(blocks, g, rng):
    """PAIR with the pseudocode's binary searches: phi and psi are nondecreasing by submodularity."""
    order = list(rng.permutation(len(blocks)))
    B = [blocks[i] for i in order]
    m = len(B)
    pre = [frozenset()]
    for b in B:
        pre.append(pre[-1] | b)
    Fpart = [0.0]
    for b in B:
        Fpart.append(Fpart[-1] + g(b))          # block values are cached from COARSEN

    def phi(j):                                  # j in 1..m, one new query for f(U_j)
        return Fpart[j] - g(pre[j])
    D = phi(m)
    if D <= 0:
        return None
    u = rng.uniform(0.0, D)
    lo, hi = 1, m                                # first j with phi(j) > u
    while lo < hi:
        mid = (lo + hi) // 2
        if phi(mid) > u:
            hi = mid
        else:
            lo = mid + 1
    j = lo
    target = u - (phi(j - 1) if j > 1 else 0.0)

    def psi(k):                                  # k in 0..j-1, nondecreasing
        return g(B[j - 1]) + g(pre[k]) - g(pre[k] | B[j - 1])
    lo, hi = 0, j - 1                            # first k with psi(k) > target
    while lo < hi:
        mid = (lo + hi) // 2
        if psi(mid) > target:
            hi = mid
        else:
            lo = mid + 1
    i = max(lo, 1)
    return B[i - 1], B[j - 1]


def coarsen(items, g, cap, rng):
    A = [frozenset([i]) for i in items]
    for b in A:
        g(b)
    Z = []
    while len(A) > 1:
        p = pair(A, g, rng)
        if p is None:
            break
        a1, a2 = p
        A.remove(a1); A.remove(a2)
        if len(a1 | a2) <= cap:
            A.append(a1 | a2)
            g(a1 | a2)
        else:
            Z += [a1, a2]
    return A + Z


def minimize(items, g, cap, rng, enumerate_cap=12):
    P = coarsen(items, g, cap, rng)
    X, EP = set(), 0.0
    for B in P:
        bl = sorted(B)
        if len(bl) > enumerate_cap:
            return None, None, P
        best, bestv = frozenset(), 0.0
        for r in range(len(bl) + 1):
            for sub in itertools.combinations(bl, r):
                v = g(frozenset(sub))
                if v < bestv:
                    best, bestv = frozenset(sub), v
        X |= best
        EP += bestv
    D_P = sum(g(B) for B in P) - g(frozenset(items))
    return frozenset(X), (EP, D_P), P


rng = np.random.default_rng(11)
print('(a) certificate on the task\'s own instances (cap 8, full window)')
for spec in json.load(open('tasks/sfm-query-complexity/versions/v3/data/samples/instances.json'))['instances'][:4]:
    ora = SFMOracle(spec)
    n = ora.n
    def f(S, ora=ora, n=n):
        m = np.zeros(n, dtype=bool)
        if S:
            m[list(S)] = True
        return float(ora.eval_mask(m))
    g = Counter(f, n)
    X, agg, P = minimize(range(n), g, 8, rng)
    EP, D_P = agg
    fX, fstar = f(X), spec['f_star']
    sizes = sorted({len(B) for B in P})
    print(f'  {spec["id"]:22s} n={n:4d} blocks={len(P):4d} sizes={sizes} queries={g.calls:6d} '
          f'f(X)={fX:10.3f} f*={fstar:10.3f} gap={fX - fstar:9.3f} D_P={D_P:9.3f} '
          f'cert 0<=gap<=D_P: {0 <= fX - fstar + 1e-9 and fX - fstar <= D_P + 1e-9} '
          f'| lower bound {EP - D_P:10.3f} <= f*: {EP - D_P <= fstar + 1e-9}', flush=True)

print('(b) exactly decomposable functions (e = 0): finest zero-defect partition and query count')
for n, blk in ((32, 4), (48, 6), (64, 8)):
    parts = [frozenset(range(i, i + blk)) for i in range(0, n, blk)]
    mats = [rng.standard_normal((blk, blk)) for _ in parts]
    W = [np.abs(m + m.T) for m in mats]
    a = [rng.uniform(-1.5, 0.5, blk) for _ in parts]
    def f(S, parts=parts, W=W, a=a, blk=blk):
        tot = 0.0
        for p, w, av in zip(parts, W, a):
            loc = sorted(p)
            idx = [k for k, v in enumerate(loc) if v in S]
            if not idx:
                continue
            comp = [k for k in range(blk) if k not in idx]
            tot += float(w[np.ix_(idx, comp)].sum()) + float(av[idx].sum())   # cut + modular: submodular
        return tot
    g = Counter(f, n)
    P = coarsen(range(n), g, n, rng)
    found = sorted(sorted(B) for B in P)
    truth = sorted(sorted(B) for B in parts)
    bound = n + (n - 1) * (3 * math.ceil(math.log2(n)) + 2)
    print(f'  n={n:3d} true blocks {len(parts)}x{blk}: recovered exactly {found == truth}; '
          f'queries {g.calls} <= claimed {bound}: {g.calls <= bound}', flush=True)
