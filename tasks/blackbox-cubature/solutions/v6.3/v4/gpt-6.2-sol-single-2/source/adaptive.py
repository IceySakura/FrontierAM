import heapq
import itertools
import math

import numpy as np
from scipy.fft import dst

from design import fejer, gauss, tensor


def trapezoids(planes):
    walls = [(0., 0.), (0., 1.)]
    breaks = [0., 1.]
    for p in planes:
        u, v = p.normal
        b = p.offset + .5*(u+v)
        if abs(v) < 1e-10*abs(u):
            s = b/u
            if 0 < s < 1:
                breaks.append(s)
        else:
            slope, intercept = -u/v, b/v
            z0, z1 = intercept, intercept+slope
            if min(z0,z1) < 1 and max(z0,z1) > 0:
                walls.append((slope, intercept))
    for (a,b),(c,d) in itertools.combinations(walls,2):
        if a != c:
            t = (d-b)/(a-c)
            if 0 < t < 1 and -.000001 < a*t+b < 1.000001:
                breaks.append(t)
    breaks = sorted(set(breaks))
    out = []
    for a,b in zip(breaks[:-1],breaks[1:]):
        if b-a < 2e-10:
            continue
        mid = (a+b)*.5
        order = sorted(walls,key=lambda w:w[0]*mid+w[1])
        for l,u in zip(order[:-1],order[1:]):
            lo,hi = l[0]*mid+l[1], u[0]*mid+u[1]
            if lo >= -1e-9 and hi <= 1+1e-9 and hi-lo > 1e-10:
                arr = np.r_[l,u].reshape(2,2)
                out.append((a,b,arr,(hi-lo)*(b-a)))
    return out


class Cell:
    def __init__(self, mapping, box, n, q, old=None, hint=None):
        self.mapping, self.box, self.n, self.d = mapping, box, n, len(n)
        d = self.d
        weights = [fejer(k)[1] for k in n]
        ts = [fejer(k)[0] for k in n]
        coords = [l+(r-l)*v for (l,r),v in zip(box, ts)]
        xx = np.meshgrid(*coords,indexing="ij")
        x = np.stack(xx,axis=-1)
        pts,jac = mapping(x)
        f = q(pts) * jac
        # Integrate all but one direction to produce directional embedded differences.
        vol = np.prod(box[:,1]-box[:,0])
        val = f
        for w in weights:
            val = np.tensordot(w, val, axes=1)
        self.value = float(val)*vol
        self.err = np.zeros(d)
        self.rough = np.zeros(d)
        self.loc = np.full(d,.5)
        for j in range(d):
            z = np.moveaxis(f,j,0)
            # Sine transform of f(cos(theta))*sin(theta): coefficients of U_k.
            theta = np.pi*np.arange(1,n[j]+1)/(n[j]+1)
            sin = np.sin(theta).reshape((n[j],)+(1,)*(d-1))
            c = dst(z*sin, type=1,axis=0)/(n[j]+1)
            energy = np.mean(c.reshape(n[j],-1)**2, axis=1)
            baseline = max(np.sum(energy[1:]), 1e-48)
            self.rough[j] = np.sqrt(np.sum(energy[-2:])/baseline)
            p = (n[j]-1)//2
            if p > 0:
                df = np.tensordot(weights[j],z,axes=1)-np.tensordot(fejer(p)[1],z[1::2],axes=1)
                moment = df
                moment2 = df*df
                for i, w in enumerate(weights):
                    if i != j:
                        moment = np.tensordot(w, moment, axes=1)
                        moment2 = np.tensordot(w, moment2, axes=1)
                self.err[j] = vol*(abs(moment)+.32*np.sqrt(max(moment2,0)))
            self.err[j] = max(self.err[j], vol*np.sqrt(energy[-1])*0.32/max(1,n[j]//7))
        self.scale = float(np.max(f)-np.min(f))*vol
        # On a p extension the new embedded difference is an observed convergence rate.
        self.rate = np.zeros(d)
        if old is not None:
            self.rate[:] = old.rate
            for j in range(d):
                if n[j]>old.n[j]:
                    self.rate[j] = min(8., self.err[j]/max(old.err[j],1e-30))
        self.depth = 0 if hint is None else hint

    def upgrade(self, q):
        d = self.d
        n = self.n
        width = self.box[:,1]-self.box[:,0]
        opts = []
        for a in range(d):
            if n[a] <= 31:
                nn = list(n)
                nn[a] = 2*n[a]+1
                cost = math.prod(n)//n[a]*(n[a]+1)
                if cost <= q.left:
                    # Try a p extension before h-splitting unless high modes remain large.
                    if n[a]<=3:
                        adequacy = 1.5
                    elif n[a]==7:
                        adequacy = 1.25 if self.rough[a]<.44 else .70
                    else:
                        smooth = self.rough[a]
                        adequacy = (1.55 if self.rate[a]<.19 or smooth<.15 else
                                    .90 if self.rate[a]<.50 or smooth<.28 else .45)
                    merit = self.err[a]*adequacy/(cost**.43)
                    opts.append((merit, 'p', a, nn))
            if width[a] > .002 and n[a]>=7:
                nn = [min(k, 7) for k in n]
                nn[a] = (7 if d==2 else 7)
                cost = 2*math.prod(nn)
                if cost <= q.left:
                    adequacy = (.53 if n[a]==7 and self.rough[a]<.44 else .90)
                    if n[a]>=15 and self.rate[a]<.15:
                        adequacy *= .55
                    merit = (self.err[a]+.09*self.err.sum())*adequacy/(cost**.43)
                    opts.append((merit,'h',a,nn))
        if not opts:
            return []
        _, action, a, nn = max(opts)
        if action=='p':
            return [Cell(self.mapping,self.box,nn,q,old=self,hint=self.depth)]
        b1 = self.box.copy()
        b2 = self.box.copy()
        b1[a,1] = b2[a,0] = self.box[a] @ np.array([.5,.5])
        return [Cell(self.mapping,b1,nn,q,hint=self.depth+1),
                Cell(self.mapping,b2,nn,q,hint=self.depth+1)]


def refine(q, maps, scale, cap=None):
    d = q.d
    old_budget = q.budget
    if cap is not None:
        q.budget = min(q.budget,q.used+cap)
    try:
        start_n = 7 if len(maps)*7**d <= .58*q.left else 3
        if len(maps)*start_n**d>q.left:
            return None
        box = np.tile([0.,1.], (d,1))
        ids = itertools.count()
        heap = []
        total = []
        for mapping in maps:
            c = Cell(mapping,box,[start_n]*d,q)
            heapq.heappush(heap,(-c.err.sum(),next(ids),c))
        while heap and q.left>=4:
            pr,_,c = heapq.heappop(heap)
            if -pr < max(scale*4e-14,1e-18):
                total.append(c)
                break
            nxt = c.upgrade(q)
            if not nxt:
                total.append(c)
            for z in nxt:
                heapq.heappush(heap,(-z.err.sum(),next(ids),z))
        total += [v[2] for v in heap]
        return math.fsum(c.value for c in total), math.fsum(c.err.sum() for c in total)
    finally:
        q.budget = old_budget


def hp2(q, planes, scale):
    maps = []
    for a,b,lines,_ in trapezoids(planes):
        def trans(x, a=a, b=b, lines=lines):
            u = a+(b-a)*x[...,0]
            down = lines[0,0]*u+lines[0,1]
            up = lines[1,0]*u+lines[1,1]
            y = down+(up-down)*x[...,1]
            return np.stack([u,y],axis=-1), (b-a)*(up-down)
        maps.append(trans)
    return refine(q,maps,scale)


def gauss2(q, planes):
    fixed = [p for p in planes if p.jump and p.variation<.002]
    varying = [p for p in planes if not (p.jump and p.variation<.002)]
    maps = trapezoids(varying)
    if not maps or len(maps)*16>q.left:
        return None
    scores = np.array([area**.48 for _,_,_,area in maps])
    ranks = []
    for a,b,bb,ar in maps:
        left = bb[:,0]*a+bb[:,1]
        right = bb[:,0]*b+bb[:,1]
        vert = max(left[1]-left[0],right[1]-right[0],.015)
        horiz = (b-a)+np.linalg.norm(right-left)/np.sqrt(2.)
        ranks.append(float(np.clip((horiz/vert)**.44,.45,2.2)))
    counts = 16 + (q.left-16*len(maps))*scores/scores.sum()
    nxy = [[max(3, math.isqrt(int(c*r))), max(3, int(c/max(3,math.isqrt(int(c*r)))))]
           for c,r in zip(counts,ranks)]
    while sum(a*b for a,b in nxy)>q.left:
        j = np.argmax([a*b for a,b in nxy])
        s = np.argmax(nxy[j])
        nxy[j][s] -= 1
    rem = q.left-sum(a*b for a,b in nxy)
    while rem>=min(min(o) for o in nxy):
        can = []
        for k, (nx,ny) in enumerate(nxy):
            for a, cost in [(0,ny),(1,nx)]:
                if cost<=rem:
                    merit = counts[k]/(nx*ny)*min(1.,(ranks[k]*ny/nx if a==0 else nx/(ranks[k]*ny))**.45)
                    can.append((merit,k,a,cost))
        if not can:
            break
        _,k,a,c = max(can)
        nxy[k][a] += 1
        rem -= c
    total = 0.
    for (a,b,bb,ar), (nx,ny) in zip(maps,nxy):
        u,w = tensor([gauss(nx),gauss(ny)])
        x = a+(b-a)*u[:,0]
        ll,uu = bb[:,0,None]*x+bb[:,1,None]
        z = np.column_stack([x,ll+(uu-ll)*u[:,1]])
        ys = q(z)-sum(p.control(z) for p in fixed)
        total += np.dot(w*(uu-ll)*(b-a),ys)
    return total + sum(p.mean for p in fixed)


def gauss3(q, planes, importance, correction=(), cap=None):
    if cap is None:
        cap=q.left
    cap=min(cap,q.left)
    d=q.d
    fixed=[p for p in planes if p.jump and (p.variation<.025 or any(g.p is p for g in correction))]
    breaks=[[0.,1.] for _ in range(d)]
    for p in planes:
        ax=np.flatnonzero(p.normal!=0)
        if len(ax)==1 and not any(p is z for z in fixed):
            a=ax[0]
            t=.5+p.offset/p.normal[a]
            if .00001<t<.99999:
                breaks[a].append(t)
    charts=[]
    for box in itertools.product(*(zip(sorted(set(z))[:-1],sorted(set(z))[1:]) for z in breaks)):
        lo,hi=np.array(box).T
        if min(hi-lo)>1e-9:
            charts.append((lo,hi-lo))
    if not charts or len(charts)*27>cap:
        return None
    w=np.array([np.prod(width)**.53 for _,width in charts])
    shares=27+(cap-27*len(charts))*w/w.sum()
    total=sum(p.mean for p in fixed)+sum(g.mean for g in correction)
    imp=np.maximum(.25*max(importance.max(),1e-15),importance)**.39
    for (lo,width),amount in zip(charts,shares):
        r=imp*np.maximum(width,.07)**.42
        r=r/np.prod(r)**(1/d)
        r=np.clip(r,.46,2.1)
        nsh=np.maximum(3,np.floor(r*amount**(1/d)).astype(int))
        while np.prod(nsh)>amount and nsh.max()>3:
            a=np.argmax(nsh/r)
            if nsh[a]<=3:
                a=np.argmax(nsh)
            nsh[a]-=1
        while True:
            allowed=np.prod(nsh)+np.prod(nsh)//nsh<=amount
            if not allowed.any():
                break
            a=np.argmax(np.where(allowed,r/nsh,-1))
            nsh[a]+=1
        sx,sw=tensor([gauss(int(n)) for n in nsh])
        x=lo+sx*width
        yy=q(x)-sum(p.control(x) for p in fixed)-sum(p.control(x) for p in correction)
        total += float(sw@yy)*np.prod(width)
    return total


def hp3(q, planes, scale, cap=None):
    breaks = [[0.,1.] for _ in range(q.d)]
    shift = 0.
    steps = []
    for p in planes:
        idx = np.flatnonzero(p.normal != 0)
        if len(idx)==1:
            ti = .5 + p.offset/p.normal[idx[0]]
            if 0.<ti<1.:
                breaks[idx[0]].append(ti)
        elif p.jump:
            steps.append(p)
            shift += p.mean
    maps = []
    for box in itertools.product(*(zip(sorted(b)[:-1],sorted(b)[1:]) for b in breaks)):
        lo,hi = np.asarray(box).T
        delta = hi-lo
        volume = np.prod(delta)
        def trans(x, lo=lo, delta=delta, volume=volume):
            return lo+x*delta, volume
        maps.append(trans)
    if steps:
        q = CorrectedQueries(q,steps)
    ans = refine(q,maps,scale,cap=cap)
    return None if ans is None else (ans[0]+shift,ans[1])


class CorrectedQueries:
    def __init__(self,q,planes):
        self.q,self.planes = q,planes

    def __getattr__(self,key):
        return getattr(self.q,key)

    def __call__(self,x):
        return self.q(x)-sum(p.control(x) for p in self.planes)

    @property
    def budget(self):
        return self.q.budget

    @budget.setter
    def budget(self, value):
        self.q.budget = value
