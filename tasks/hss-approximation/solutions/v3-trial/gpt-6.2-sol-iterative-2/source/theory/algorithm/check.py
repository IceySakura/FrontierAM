"""Synthetic exact-HSS and column-count smoke test, independent of host oracle."""

import numpy as np

from bundled import acquire_bundled, full_schedule, query_count
from coarse import expand
from rounding import compress


class DenseTestOracle:
    def __init__(self, a, L, k):
        self.N,self.L,self.k = len(a),L,k
        self.a,self.used = a,0

    def matvec(self, x):
        self.used += x.shape[1]
        return self.a@x

    def rmatvec(self, x):
        self.used += x.shape[1]
        return self.a.T@x


def check():
    rng = np.random.default_rng(53712)
    for L,k in ((1,1),(3,2),(5,3),(7,4)):
        b = 2*k
        shapes = [(1<<d,b,k) for d in range(1,L+1)]
        u = [np.linalg.qr(rng.standard_normal(s))[0] for s in shapes]
        v = [np.linalg.qr(rng.standard_normal(s))[0] for s in shapes]
        d = [rng.standard_normal((s[0],b,b)) for s in shapes]
        a = expand((rng.standard_normal((b,b)),u,v,d))
        o = DenseTestOracle(a,L,k)
        h,p,_,r,_ = full_schedule(L,k)
        schedule = h,p,2*p+5,r,2*r+5
        out = acquire_bundled(o,*schedule,rng)
        assert o.used == query_count(L,k,*schedule)
        err = np.linalg.norm(out-a)/np.linalg.norm(a)
        assert err < 1.e-9, (L,k,err)
        recon = expand(compress(out,L,k))
        err = np.linalg.norm(recon-a)/np.linalg.norm(a)
        assert err < 1.e-9, (L,k,err)
        print(f"L={L} k={k} queries={o.used} relative_error={err:.3g}")


if __name__ == "__main__":
    check()
