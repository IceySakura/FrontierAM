"""Two-stage surrogate with one shared inner sketch across all fronts."""

from dataclasses import dataclass
from math import isqrt
import numpy as np

from coarse import checkpoint_depths, learn, learn_from, read_cross, sign


@dataclass
class Chart:
    block: slice
    rows: np.ndarray
    cols: np.ndarray
    placement: np.ndarray


class VirtualBundle:
    """The full virtual operator preserves cross-chart leakage explicitly."""

    def __init__(self, oracle, charts, width, subtraction):
        self.oracle = oracle
        self.charts = charts
        self.width = width
        self.subtraction = subtraction

    def apply(self, inputs, transpose=False):
        s = inputs[0].shape[1]
        w = np.zeros((self.oracle.N,s))
        for chart,x in zip(self.charts,inputs):
            f = chart.rows if transpose else chart.cols
            w[chart.block] += f @ x[chart.placement]
        if transpose:
            y = self.oracle.rmatvec(w)-self.subtraction.T @ w
        else:
            y = self.oracle.matvec(w)-self.subtraction @ w
        out = []
        for chart in self.charts:
            f = chart.cols if transpose else chart.rows
            z = np.zeros((self.width,s))
            z[chart.placement] = f.T @ y[chart.block]
            out.append(z)
        return out


def make_bundle(o, levels, p, h, fs, root):
    b = max(2*o.k,p)
    n = b << h
    charts = []
    diag = np.zeros((o.N,o.N))
    for d,fs_d in [(0,[root]),*((d,fs[d]) for d in levels)]:
        for f in fs_d:
            left = f.hu-f.u@(f.u.T@f.hu)
            right = f.hv-f.v@(f.v.T@f.hv)
            leaf = 2*o.k if d==levels[-1] else p
            idx = np.arange(left.shape[1])
            idx = (idx//leaf)*b + idx%leaf
            charts.append(Chart(f.block,left,right,idx))
            if d:
                diag[f.block,f.block] += (f.wu@f.row_cross)@f.v.T+(f.u@f.col_cross)@f.wv.T
    return VirtualBundle(o,charts,n,diag), b


def broadcast_sketches(op,h,s,rng):
    n,m = op.width,len(op.charts)
    result = [[] for _ in range(m)]
    a,b = sign(rng,m), sign(rng,m)
    for d in range(1,h+1):
        nb = 1<<d
        replies = []
        for transpose,sgn in ((False,a),(True,b)):
            g = rng.standard_normal((nb,n//nb,s))
            alpha = rng.uniform(-1.,1.,(nb,1,s))
            x = np.concatenate((g,g*alpha),axis=-1).reshape(n,2*s)
            ys = op.apply([e*x for e in sgn],transpose)
            want = []
            for e,z in zip(sgn,ys):
                t = z.reshape(nb,n//nb,2*s)
                want.append(e*(t[:,:,s:]-alpha*t[:,:,:s]))
            replies.append(want)
        for bank,y,z in zip(result,*replies):
            bank.append((y,z))
    return result


def grouped_read(op, models, h, rank, width, rng):
    n = op.width
    for d in range(1,h+1):
        forward, reverse, signs = [], [], []
        for fs,_ in models:
            fs = fs[d]
            a,b = sign(rng,len(fs)),sign(rng,len(fs))
            signs.append((a,b))
            p,q = np.zeros((n,rank)),np.zeros((n,rank))
            for ai,bi,f in zip(a,b,fs):
                r = f.u.shape[1]
                p[f.block,:r],q[f.block,:r] = ai*f.v,bi*f.u
            forward.append(p)
            reverse.append(q)
        ys,zs = op.apply(forward),op.apply(reverse,True)
        for (fs,_),(a,b),y,z in zip(models,signs,ys,zs):
            for ai,bi,f in zip(a,b,fs[d]):
                r = f.u.shape[1]
                f.row_cross = ai*(f.wu.T@y[f.block,:r])
                f.col_cross = bi*(f.wv.T@z[f.block,:r]).T

    probes, signs, flats = [], [], []
    for fs,root in models:
        flat = [root,*(f for d in range(1,h+1) for f in fs[d])]
        a = sign(rng,len(flat))
        x = np.zeros((n,width))
        for ai,f in zip(a,flat):
            x[f.block,:f.wv.shape[1]] += ai*f.wv
        flats.append(flat)
        probes.append(x)
        signs.append(a)
    ys = op.apply(probes)
    out = op.subtraction.copy()
    for chart,flat,a,x,y in zip(op.charts,flats,signs,probes,ys):
        block = np.zeros((n,n))
        for f in flat[1:]:
            rf,cf = f.wu@f.row_cross,f.u@f.col_cross
            y[f.block] -= rf@(f.v.T@x[f.block])+cf@(f.wv.T@x[f.block])
            block[f.block,f.block] += rf@f.v.T+cf@f.wv.T
        for ai,f in zip(a,flat):
            r = f.wv.shape[1]
            coeff = ai*(f.wu.T@y[f.block,:r])
            block[f.block,f.block] += (f.wu@coeff)@f.wv.T
        c = chart.placement
        out[chart.block,chart.block] += chart.rows@block[np.ix_(c,c)]@chart.cols.T
    return out


def acquire_bundled(o,h,p,s,rank,inner_s,rng):
    levels = checkpoint_depths(o.L,h,enlarged_leaves=True)
    fs,root = learn(o,levels,p,s,rng,save_inputs=True)
    read_cross(o,fs,levels,rng)
    op,b = make_bundle(o,levels,p,h,fs,root)
    results = broadcast_sketches(op,h,inner_s,rng)
    inner_levels = list(range(1,h+1))
    models = [learn_from(op.width,inner_levels,rank,sketches) for sketches in results]
    return grouped_read(op,models,h,rank,max(b,2*rank),rng)


def query_count(L,k,h,p,s,rank,inner_s):
    m = len(checkpoint_depths(L,h,enlarged_leaves=True))
    return (4*s+2*p)*m + (4*inner_s+2*rank)*h + max(2*k,p,2*rank)


def full_schedule(L,k,thin=False):
    h = isqrt(L-1)+1
    m = len(checkpoint_depths(L,h,enlarged_leaves=True))
    p = k*(isqrt(m-1)+1 if thin else m)
    rank = k+2*p
    return h,p,256*p,rank,256*rank


def budgeted_schedule(L,k,budget):
    exact = full_schedule(L,k)
    if query_count(L,k,*exact) <= budget:
        return exact
    cand = []
    for h in range(1,exact[0]+1):
        m = len(checkpoint_depths(L,h,enlarged_leaves=True))
        for p in range(1,k+1):
            for rank in range(1,k+1):
                width = max(2*k,p,2*rank)
                remain = budget-2*p*m-2*rank*h-width
                if remain < 4*(m+h):
                    continue
                s = remain//(4*(m+h))
                sp = s+(remain-4*(m+h)*s)//(4*m)
                schedule = h,p,sp,rank,s
                cand.append((min(p,sp)+min(rank,s),min(p,sp,rank,s),s,h,schedule))
    return max(cand)[-1] if cand else None
