"""Nested quadrature on planar regions of the square."""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import roots_legendre


def patterson():
    positive = np.array([
        0., .1124889431331866, .2233866864289669, .3311353932579768,
        .4342437493468026, .5313197436443756, .6211029467372264, .7024962064915271,
        .7745966692414834, .8367259381688687, .8884592328722570, .9296548574297401,
        .9604912687080203, .9815311495537401, .9938319632127550, .9990981249676676
    ])
    weights = [
        [.8888888888888889,.5555555555555556],
        [.4509165386584741,.4013974147759622,.2684880898683334,.1046562260264673],
        [.2255104997982067,.2191568584015875,.2006285293769890,.1715119091363914,
         .1344152552437842,.09292719531512454,.05160328299707974,.01700171962994026],
        [.1127552567207687,.1119568730209535,.1095784210559246,.1056698935802348,
         .1003142786117956,.09362710998126447,.08575592004999035,.07687962049900353,
         .06720775429599070,.05697950949412336,.04646289326175799,.03595710330712932,
         .02580759809617665,.01644604985438781,.008434565739321106,.002544780791561874],
    ]
    t = (1 + np.r_[-positive[:0:-1],positive])*.5
    rules = []
    for level, w in enumerate(weights):
        stride = 2**(3-level)
        idx = np.arange(stride-1,31,stride)
        w = np.asarray(w)
        rules.append((idx,np.r_[w[:0:-1],w]*.5))
    return t, rules


NODES, RULES = patterson()


@dataclass
class Patch:
    left: float
    right: float
    low: tuple
    high: tuple
    level: list
    width: float
    values: np.ndarray = field(default_factory=lambda: np.full((31,31),np.nan))
    score: np.ndarray = field(default_factory=lambda: np.zeros(2))
    val: float = 0.

    def nodes(self, axis, shear):
        i = RULES[self.level[0]][0]
        j = RULES[self.level[1]][0]
        ii, jj = np.meshgrid(i,j,indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        needed = np.isnan(self.values[ii,jj])
        ii, jj = ii[needed], jj[needed]
        u = self.left+(self.right-self.left)*NODES[ii]
        a = self.low[0]+self.low[1]*u
        b = self.high[0]+self.high[1]*u
        v = a+(b-a)*NODES[jj]
        x = np.empty((len(u),2))
        x[:,axis] = u+shear*v
        x[:,1-axis] = v
        return x, ii, jj, (b-a)*(self.right-self.left)

    def refresh(self, full):
        i, wi = RULES[self.level[0]]
        j, wj = RULES[self.level[1]]
        z = self.values[np.ix_(i,j)]
        self.val = wi @ z @ wj
        for ax, m in enumerate(self.level):
            idx, wf = RULES[m-1] if m else (np.array([15]),np.ones(1))
            if ax==0:
                v = wi @ z - wf @ self.values[np.ix_(idx,j)]
                other = wj
            else:
                v = z @ wj - self.values[np.ix_(i,idx)] @ wf
                other = wi
            err = abs(other @ v) + .32*(other @ abs(v))
            factor = .12 if m == 0 else (.075 if m == 1 else .034)
            self.score[ax] = factor*err + full*1e-14


def geometry(models):
    # A shear puts the most common orientation along a coordinate axis.
    planes = []
    for m in models:
        n = m.normal
        b = m.offset if hasattr(m,"offset") else m.intercept
        scale = np.linalg.norm(n)
        planes.append((n/scale,b/scale))
    normals = np.array([p[0] for p in planes])
    votes = (np.abs(normals@normals.T)>.9999998).sum(axis=1)
    active = normals[np.argmax(votes)]
    axis = int(np.argmax(abs(active)))
    shear = -active[1-axis]/active[axis]
    a, b = min(0.,-shear),max(1.,1-shear)
    breaks = [a,b,0.,1.,-shear,1-shear]
    straight = [(0.,0.),(1.,0.)]
    if abs(shear)>1e-8:
        straight += [(0.,-1/shear),(1/shear,-1/shear)]
    lines = []
    for n,r in planes:
        vy = n[axis]*shear+n[1-axis]
        if abs(vy)<4e-5:
            if abs(n[axis]) > .1 and a < r/n[axis] < b:
                breaks.append(r/n[axis])
        else:
            lines.append((r/vy,-n[axis]/vy))
    all_lines = straight+lines
    for i, (c,d) in enumerate(all_lines):
        for e, f in all_lines[i+1:]:
            if abs(d-f)>1e-7:
                u = (e-c)/(d-f)
                v = c+d*u
                if a <= u <= b and -.00001 <= v <= 1.00001 and -.00001 <= u+shear*v <= 1.00001:
                    breaks.append(u)
    u = sorted(breaks)
    u = [u[0]]+[v for l,v in zip(u[:-1],u[1:]) if v-l>1e-8]
    patches = []
    for l,r in zip(u[:-1],u[1:]):
        mid = (l+r)*.5
        v = [c+d*mid for c,d in straight]
        if abs(shear)>1e-8:
            lower = max((0,2 if shear>0 else 3),key=lambda j:v[j])
            upper = min((1,3 if shear>0 else 2),key=lambda j:v[j])
        else:
            lower,upper = 0,1
        if v[upper]-v[lower] < 1e-10:
            continue
        selected = [straight[lower]] + sorted(
            [(c,d) for c,d in lines if v[lower]+1e-9 < c+d*mid < v[upper]-1e-9],
            key=lambda z:z[0]+z[1]*mid) + [straight[upper]]
        for low,high in zip(selected[:-1],selected[1:]):
            w = (high[0]-low[0])+(high[1]-low[1])*mid
            length = r-l
            level = [int(length > .105),int(w > .23)]
            if w*length > .18:
                level = [1,1]
            elif w*length < .00012:
                level = [0,0]
            patches.append(Patch(l,r,low,high,level,w))
    return axis,shear,patches


def integrate(oracle, models, correction, sd):
    axis,shear,patches = geometry(models)
    if not patches:
        return None
    mincost = sum(np.prod([len(RULES[l][0]) for l in p.level]) for p in patches)
    if mincost * 2.6 > oracle.left or len(patches)>20:
        return None

    def acquire(parts):
        ns = [p.nodes(axis,shear) for p in parts]
        x = np.concatenate([a[0] for a in ns])
        y = oracle(x) - correction(x)
        k = 0
        for p, (_,ii,jj,jac) in zip(parts,ns):
            p.values[ii,jj] = y[k:k+len(ii)]*jac
            p.refresh(sd)
            k += len(ii)

    acquire(patches)
    while oracle.left >= 12:
        candidates = []
        for i,p in enumerate(patches):
            for j in range(2):
                u = p.level[j]
                if u==3:
                    continue
                size = 2**(u+2)*len(RULES[p.level[1-j]][0])
                if size <= oracle.left:
                    candidates.append((p.score[j]/size**.33,i,j,size))
        if not candidates:
            break
        value,i,j,size = max(candidates)
        patches[i].level[j] += 1
        acquire([patches[i]])
    return float(sum(p.val for p in patches))


def parallel_gauss(oracle, models):
    """Anisotropic tensor rules on a set of validated parallel strips."""
    axis,shear,patches = geometry(models)
    if not patches or len(patches)>13:
        return None
    width = np.array([p.width for p in patches])
    length = np.array([p.right-p.left for p in patches])
    target = 19 if abs(shear)<.58 else 18
    ninner = np.clip(np.ceil(target*width**.65),5,target).astype(int)
    out = np.full(len(patches),3)
    costs = int(ninner@out)
    if costs >= .7*oracle.left:
        return None
    priority = (width*length)**.26*length**.55
    while np.any(ninner+costs <= oracle.left):
        k = np.argmax(priority/out**1.15*(ninner+costs<=oracle.left))
        out[k] += 1
        costs += ninner[k]
    xx,ww = [],[]
    for p,n,m in zip(patches,out,ninner):
        u,a = roots_legendre(int(n))
        v,b = roots_legendre(int(m))
        u = p.left+(.5*u+.5)*(p.right-p.left)
        lo = p.low[0]+p.low[1]*u
        hi = p.high[0]+p.high[1]*u
        y = lo[:,None]+(.5*v+.5)*(hi-lo)[:,None]
        z = u[:,None]+shear*y
        pt = np.empty((n,m,2))
        pt[:,:,axis] = z
        pt[:,:,1-axis] = y
        w = a[:,None]*b[None,:]*(hi-lo)[:,None]*.25*(p.right-p.left)
        xx.append(pt.reshape(-1,2))
        ww.append(w.ravel())
    return float(np.concatenate(ww)@oracle(np.concatenate(xx)))
