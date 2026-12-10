"""EN26 §§4,9: original-set calibration, historical rows and one-arc extraction."""
import heapq
from dataclasses import dataclass

import numpy as np


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length()-1
        mask ^= b


def chain(blocks, order):
    v = 0
    result = [v]
    for j in order:
        v |= blocks[j]
        result.append(v)
    return result


@dataclass
class Row:
    # The historical partition/order/DAG and m (equivalent timestamp) never change.
    blocks: tuple
    order: tuple | None   # None = graph row
    edges: tuple
    m: float
    a: np.ndarray
    original: np.ndarray  # §9 per-element x_i (uniform within each historical block)
    ancestor_sum: np.ndarray  # §9 S_{i,z}
    current: np.ndarray
    creation_sigma: float


class Graph:
    def __init__(self, n, real=float):
        self.n = n
        self.real = real
        self.dtype = float if real is float else object
        self.full = (1 << n)-1
        self.blocks = tuple(1 << i for i in range(n))
        self.sizes = np.full(n,real(1))
        self.roots = list(range(n))
        self.anc = list(self.blocks)     # original-element sets, including self
        self.desc = list(self.blocks)
        self.edges = ()
        self.original_edges = []
        self.rows = []

    def calibrate(self, session):
        self.A = [self.full ^ self.anc[r] for r in self.roots]
        session.values([v for a,b in zip(self.A,self.blocks) for v in (a, a|b)])

    def separation(self, session, w):
        n = len(w)
        for u,v in self.edges:
            if w[u] > w[v]:
                a = np.full(n,self.real(0))
                a[u],a[v] = self.real(1),self.real(-1)
                return a, None
        if not self.edges:
            order = tuple(map(int, np.argsort(-w, kind="stable")))
        else:
            # Reverse topological ordering within equal-weight groups, using the
            # smallest original representative among currently admissible ties.
            count, pred = [0]*n, [[] for _ in range(n)]
            for u,v in self.edges:
                count[u] += 1
                pred[v].append(u)
            pool = [(-w[i], i) for i in range(n) if not count[i]]
            heapq.heapify(pool)
            ordered = []
            while pool:
                _, x = heapq.heappop(pool)
                ordered.append(x)
                for i in pred[x]:
                    count[i] -= 1
                    if not count[i]:
                        heapq.heappush(pool,(-w[i],i))
            order = tuple(ordered)
        raw = session.values(chain(self.blocks,order))
        slid = raw - session.m
        slid[0] = slid[-1] = self.real(0)
        a = np.empty(n,dtype=self.dtype)
        a[list(order)] = np.diff(slid)
        return a, order

    def store(self, a, order, m, sigma):
        if len(self.blocks) == self.n:
            original = a.copy()
        else:
            original = np.empty(self.n,dtype=self.dtype)
            for block,value in zip(self.blocks,a):
                original[list(bits(block))] = value/block.bit_count()
        sums = (original.copy() if not self.original_edges else
                np.array([original[list(bits(ac))].sum() for ac in self.anc]))
        self.rows.append(Row(self.blocks, order, self.edges, m, a, original, sums, a, sigma))

    def insert(self, u, z):
        i, j = self.roots[u], self.roots[z]
        if self.desc[i] & (1 << j):
            raise ArithmeticError("arc already implied")
        merge = bool(self.desc[j] & (1 << i))
        before, after = self.anc[i], self.desc[j]
        self.original_edges.append((i,j))
        # Each newly acquired ordered original pair updates §9's sums once.
        for k in bits(after):
            add = list(bits(before & ~self.anc[k]))
            if add:
                for row in self.rows:
                    row.ancestor_sum[k] += row.original[add].sum()
            self.anc[k] |= before
        for k in bits(before):
            self.desc[k] |= after
        if merge:
            self.blocks = tuple(dict.fromkeys(a & d for a,d in zip(self.anc,self.desc)))
            self.sizes = np.sqrt(np.array([self.real(b.bit_count()) for b in self.blocks]))
            self.roots = [next(bits(b)) for b in self.blocks]
            ix = {k:j for j,b in enumerate(self.blocks) for k in bits(b)}
            self.edges = tuple(sorted({(ix[u],ix[v]) for u,v in self.original_edges if ix[u]!=ix[v]}))
            for row in self.rows:
                # Sum the historical compressed coordinates, not rounded products
                # of the expanded vector with a projection.
                current = np.full(len(self.blocks),self.real(0))
                for block, val in zip(row.blocks,row.a):
                    current[ix[next(bits(block))]] += val
                row.current = current
        else:
            self.edges = tuple(sorted((*self.edges,(u,z))))
        return merge

    def basis(self):
        J = np.full((self.n,len(self.blocks)),self.real(0))
        for j,b in enumerate(self.blocks):
            J[list(bits(b)),j] = 1/self.sizes[j]
        return J


def extract_arc(graph, s, rows, alpha, y, theta, beta, delta):
    """Lemmas 6–7. None means sliding during binary search certified optimality."""
    guard = (len(rows)*(graph.n-1)-1)*(beta-delta)
    for z, A in enumerate(graph.A):
        c = 0 if not A else s.cache[A]-s.m
        if theta*c > guard:
            break
    else:
        raise ArithmeticError("certificate has no guarded head")
    inside = [i for i,b in enumerate(graph.blocks) if b & A]
    beta_A = np.maximum(-y[inside],0).sum()
    if delta > beta_A:
        return inside[0],z
    gaps = [p*(r.ancestor_sum[graph.roots[z]] +
               (c-(r.m-s.m) if r.order is not None else 0)) for r,p in zip(rows,alpha)]
    best = max(gaps)
    j = next(i for i,v in enumerate(gaps) if v == best and (best != 0 or rows[i].order is not None))
    r,p = rows[j],alpha[j]
    threshold = beta_A-delta
    if r.order is None:
        for u in inside:
            if max(y[u],0)-p*r.current[u] > threshold:
                return u,z
        raise ArithmeticError("graph gap yielded no tail")
    order = [i for i in r.order if r.blocks[i] & A]
    old_to_cur = {v:k for k,b in enumerate(graph.blocks) for v in bits(b)}
    by_old = {v:k for k,b in enumerate(r.blocks) for v in bits(b)}
    baseline = np.full(len(r.blocks),graph.real(0))
    for k in inside:
        baseline[by_old[graph.roots[k]]] = max(y[k],0)
    prefixes = chain(r.blocks,order)
    base = np.r_[graph.real(0), np.cumsum(baseline[order])]
    old_sums = np.r_[graph.real(0), np.cumsum(r.a[order])]
    lo, hi, plo = 0, len(order), graph.real(0)
    while hi-lo > 1:
        mid = (lo+hi)//2
        raw = s.values([prefixes[mid]])[0]
        if sum(a*(row.m-s.m) for a,row in zip(alpha,rows) if row.order is not None) >= beta:
            return None
        pmid = base[mid] + p*(raw-r.m-old_sums[mid])  # proper old prefix
        if pmid-plo > (mid-lo)*threshold:
            hi = mid
        else:
            lo,plo = mid,pmid
    return old_to_cur[next(bits(r.blocks[order[lo]]))],z
