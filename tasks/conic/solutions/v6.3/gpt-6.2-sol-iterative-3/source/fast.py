"""Native homogeneous solver entry point."""
import numpy as np
from problem import I, V, D, bind, ip, DEBUG

_fast_ipm = bind("fast_ipm", [I,I,I,V,V,V,V,V,V,V,V,V,D,I,D,D,I,I,I,I,D,V,V,V], I)
_fast_admm = bind("fast_admm", [I,I,I,V,V,V,V,V,V,V,V,V,D,I,I,I,I,V,V,V], I)
_fast_polish = bind("fast_polish", [I,I,I,V,V,V,V,V,V,V,V,V,D,I,V,V,V], I)
_fast_network = bind("fast_network", [I,I,I,V,V,V,V,V,V,D,I,V,V,V], I)


def solve_fast(p, *, seconds, mode=0, delta=.985, exp_weight=.55, scl=8, max_iter=100,
               homogeneous=True, reg=1e-8):
    x, s, z = np.empty(p.n), np.empty(p.m), np.empty(p.m)
    A, P = p.A, p.P
    st = _fast_ipm(p.n,p.m,len(p.blocks),ip(p.blocks),ip(A.indptr),ip(A.indices),ip(A.data),
                   ip(P.indptr),ip(P.indices),ip(P.data),ip(p.q),ip(p.b),seconds,mode,
                   delta,exp_weight,scl,max_iter,DEBUG,int(homogeneous),reg,ip(x),ip(s),ip(z))
    if st==1:
        return p.verify(x,s,z,tol=9.7e-9), (x,s,z)
    if st==2:
        return p.certificate_p(z,tol=9.65e-9), None
    if st==3:
        return p.certificate_d(x,s,tol=9.65e-9), None
    if st==4:
        return p.verify(x,s,z,tol=9.7e-9), (x,s,z)
    return None,None


def solve_admm(p, *, seconds, mode=0, max_iter=3500, warm=None):
    if warm is None:
        x,s,z = np.empty(p.n),np.empty(p.m),np.empty(p.m)
    else:
        x,s,z = [v.copy() for v in warm]
    A,P=p.A,p.P
    st = _fast_admm(p.n,p.m,len(p.blocks),ip(p.blocks),ip(A.indptr),ip(A.indices),ip(A.data),
                    ip(P.indptr),ip(P.indices),ip(P.data),ip(p.q),ip(p.b),seconds,
                    DEBUG,mode,max_iter,int(warm is not None),ip(x),ip(s),ip(z))
    if st==1:
        return p.verify(x,s,z)
    if st==2:
        return p.certificate_p(z)
    if st==3:
        return p.certificate_d(x,s)
    return None


def polish(p, x, z, *, seconds=.1):
    x = x.copy()
    z = z.copy()
    s = p.b-p.A@x
    A,P=p.A,p.P
    ok = _fast_polish(p.n,p.m,len(p.blocks),ip(p.blocks),ip(A.indptr),ip(A.indices),ip(A.data),
                       ip(P.indptr),ip(P.indices),ip(P.data),ip(p.q),ip(p.b),
                       seconds,DEBUG,ip(x),ip(s),ip(z))
    return p.verify(x,s,z) if ok else None


def solve_network(p, seconds):
    if p.P.nnz:
        return None
    x,s,z=np.empty(p.n),np.empty(p.m),np.empty(p.m)
    A=p.A
    st=_fast_network(p.n,p.m,len(p.blocks),ip(p.blocks),ip(A.indptr),ip(A.indices),ip(A.data),
                     ip(p.q),ip(p.b),seconds,DEBUG,ip(x),ip(s),ip(z))
    if st==1:
        return p.verify(x,s,z)
    if st==2:
        return p.certificate_p(z)
    return None
