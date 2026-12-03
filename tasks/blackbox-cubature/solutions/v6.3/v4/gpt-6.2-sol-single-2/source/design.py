import itertools
import math
import time
from functools import lru_cache

import numpy as np
from scipy.stats import qmc
from scipy.fft import fft, ifft


def dyadic(d, n, seed):
    if n <= 0:
        return np.empty((0, d))
    m = (int(n) - 1).bit_length()
    return qmc.Sobol(d, scramble=True, seed=int(seed)).random_base2(m)[:n]


def interlaced(d, n, seed, order=2):
    if n < 8:
        return dyadic(d,n,seed)
    m=(int(n)-1).bit_length()
    b=52//order
    points=qmc.Sobol(d*order,scramble=True,bits=b,seed=int(seed)).random_base2(m)[:n]
    bits=(points*(1<<b)).astype(np.uint64).reshape(n,d,order)
    merged=np.zeros((n,d),np.uint64)
    one=np.uint64(1)
    for j in range(b):
        for k in range(order):
            merged=(merged<<one)|((bits[:,:,k]>>np.uint64(b-j-1))&one)
    return merged.astype(float)/(1<<(order*b))


class Queries:
    def __init__(self, evaluate, d, budget, seed):
        self.evaluate = evaluate
        self.d = d
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.design_rng = np.random.default_rng(np.random.SeedSequence([int(seed) % 2**64, 0x8452, 0x931F]))
        self.used = 0
        self.points = []
        self.values = []
        self.store = {}
        self.grad_data = None
        self.crossings = []
        self.provisional = None
        self.deadline = time.monotonic()+25.0

    def seed(self):
        return int(self.rng.integers(2**32))

    def sobol(self, n, centered=False):
        return dyadic(self.d, n, self.seed()) - (0.5 if centered else 0)

    @property
    def left(self):
        return self.budget - self.used

    def __call__(self, points):
        p = np.asarray(points, dtype=float)
        shp = p.shape[:-1]
        p = np.clip(np.ascontiguousarray(p.reshape(-1, self.d)), 0.0, 1.0)
        if not np.all(np.isfinite(p)):
            raise ValueError("Nonfinite query coordinate")
        out = np.empty(len(p))
        todo = {}
        for i, row in enumerate(p):
            k = row.tobytes()
            v = self.store.get(k)
            if v is None:
                todo.setdefault(k, []).append(i)
            else:
                out[i] = v
        if len(todo) > self.left:
            raise BudgetError
        inds = [v[0] for v in todo.values()]
        for s in range(0, len(inds), 512):
            part = p[inds[s:s+512]]
            y = np.asarray(self.evaluate(part), dtype=float).reshape(-1)
            if len(y) != len(part):
                raise ValueError("Wrong function value count")
            self.points.append(part)
            self.values.append(y)
            self.used += len(y)
            for row, val in zip(part, y):
                key = row.tobytes()
                self.store[key] = val
                out[todo[key]] = val
        return out.reshape(shp)

    def data(self):
        return np.concatenate(self.points), np.concatenate(self.values)


class BudgetError(Exception):
    pass


@lru_cache(maxsize=128)
def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x+1)*0.5, w*0.5


@lru_cache(maxsize=128)
def fejer(n):
    k = np.arange(1, n+1)
    a = np.pi*k/(n+1)
    b = 2*np.arange((n+1)//2)+1
    w = 2/(n+1)*np.sin(a)*(np.sin(a[:, None]*b)/b).sum(axis=1)
    return (1-np.cos(a))*0.5, w


def tensor(rules):
    if not rules:
        return np.empty((1,0)), np.ones(1)
    x = np.meshgrid(*(p[0] for p in rules), indexing='ij')
    w = np.meshgrid(*(p[1] for p in rules), indexing='ij')
    return np.column_stack([z.ravel() for z in x]), np.prod(w, axis=0).ravel()


@lru_cache(maxsize=64)
def lattice_generators(m, d):
    def prime(k):
        return k>=2 and (k==2 or (k%2 and all(k%j for j in range(3,math.isqrt(k)+1,2))))
    n = m
    while n > 2 and not prime(n):
        n -= 1
    factors = []
    k = n-1
    for p in range(2,math.isqrt(k)+1):
        if k % p == 0:
            factors.append(p)
            while k % p == 0:
                k //= p
    if k > 1:
        factors.append(k)
    root = next((j for j in range(2,n) if all(pow(j,(n-1)//p,n)!=1 for p in factors)),1)
    order = np.array([pow(root,j,n) for j in range(n-1)])
    x = order/n
    f = x*(1-x)
    kernel = (1.0-6*f)*.52+(1.0-30*f*f)*.49
    fk = fft(kernel)
    z = [1]
    power = 1+kernel
    for i in range(1,d):
        each = ifft(fft(power).conj()*fk).real
        a = int(np.argmin(each[:max(1,(n-1)//2)]))
        z.append(order[a])
        power *= 1+np.roll(kernel,-a)*(.98**i)
    return n,np.array(z)


def lattice(q, count, importance=None, periodize=True, rng=None):
    if count<32:
        return q.sobol(count)
    n,z = lattice_generators(count, q.d)
    if importance is not None:
        zz = z.copy()
        zz[np.argsort(-importance)] = z
        z = zz
    t = ((np.arange(n)[:,None]*z[None,:])%n)/n
    t = (t+(q.rng if rng is None else rng).random(q.d))%1
    if periodize:
        t = 1-np.abs(2*t-1)
    if n<count:
        t = np.vstack([t, q.sobol(count-n)])
    return t


def axis_stratified(q, planes, importance):
    entries={}
    for p in planes:
        active=np.flatnonzero(p.normal!=0)
        if not p.jump or len(active)!=1:
            continue
        a=int(active[0])
        t=.5+p.offset/p.normal[a]
        if .0001<t<.9999 and p.precision<4e-6:
            entries.setdefault(a,[]).append((float(t),abs(p.jump),p.variation))
    if not entries or q.left<500:
        return None
    a=max(entries, key=lambda a:sum((min(v,1.)+.2)*s*min(t,1-t)**.4 for t,s,v in entries[a]))
    desc=entries[a]
    if not any(v>.025 for _,_,v in desc):
        return None
    t=np.array([0.]+sorted(set(p[0] for p in desc))+[1.])
    keep=np.r_[True,np.diff(t)>1.5e-5]
    keep[-1]=True
    t=t[keep]
    widths=np.diff(t)
    n=q.left
    if len(widths)*36>n:
        return None
    w=widths**.76
    ideal=20+(n-20*len(w))*w/w.sum()
    # A small preference for dyadic sizes makes each conditional rule more even.
    nn=np.floor(ideal).astype(int)
    for i in range(len(nn)):
        b=1<<(int(nn[i])-1).bit_length()
        if abs(nn[i]-b)<.19*b:
            nn[i]=b
        elif abs(nn[i]-b//2)<.19*b//2:
            nn[i]=b//2
    while nn.sum()>n:
        j=np.argmax(nn-ideal)
        nn[j]-=1
    while nn.sum()<n:
        j=np.argmax(ideal-nn)
        nn[j]+=1
    rank=np.argsort(-importance)
    rank=np.r_[rank[rank!=a],a]
    pts=[]
    weights=[]
    for l,dw,m in zip(t[:-1],widths,nn):
        seed=int(q.design_rng.integers(2**32))
        z=dyadic(q.d,int(m),seed)
        z[:,rank]=z.copy()
        z[:,a]=l+dw*z[:,a]
        pts.append(z)
        weights.append(np.full(m,dw/m))
    return np.vstack(pts),np.concatenate(weights)


@lru_cache(maxsize=16)
def subsets(d):
    return ((np.arange(2**d)[:, None] >> np.arange(d)) & 1).astype(np.longdouble)


def halfspace_volume(a, b):
    """Volume of a @ x < b for centered unit coordinates."""
    if not np.any(a):
        return float(b > 0)
    w = np.abs(a)
    w = w[w > np.max(w)*1e-8]
    w = w.astype(np.longdouble)
    s = w.sum()/2
    if abs(b) >= s:
        return float(b > 0)
    t = s - abs(b)
    mask = subsets(len(w))
    u = t - (mask * w).sum(axis=1)
    terms = np.maximum(u, 0)**len(w)
    signs = 1-2*(mask.sum(axis=1).astype(int) % 2)
    ans = np.sum(terms*signs)/(math.factorial(len(w))*np.prod(w))
    scale=np.prod(w/np.max(w))
    if not (0 <= ans <= 0.500001) or scale<2e-9:
        # Small leading weights give catastrophic cancellation in truncated powers.
        # Marginalize over them by Gaussian integration of the larger-weight spline.
        large = w >= np.max(w)*0.025
        big = w[large]
        little = w[~large]
        mask = subsets(len(big))
        knots = (mask*big).sum(axis=1)
        signs = 1-2*(mask.sum(axis=1).astype(int) % 2)
        xs, ws = tensor([gauss(4)] * len(little))
        v = (t - xs@little)[:, None] - knots[None, :]
        ans = (ws @ ((np.maximum(v, 0)**len(big)) @ signs))/(math.factorial(len(big))*np.prod(big))
    ans = float(np.clip(ans, 0, 0.5))
    return 1-ans if b > 0 else ans
