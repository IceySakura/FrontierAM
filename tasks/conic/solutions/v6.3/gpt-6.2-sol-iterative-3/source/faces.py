"""Reductions for polyhedral faces of SOC and exponential cones."""
import numpy as np

from problem import Problem, Matrix, ZERO, NONNEG, SOC, EXP, ROOT2, norm, log


def reduce_faces(p):
    if p.m>450000:
        return None
    deg=np.bincount(p.A.indices,minlength=p.m)
    special={}
    for t,j,d,*_ in p.blocks:
        if t==SOC and p.b[j]==0. and not deg[j]:
            special[int(j)]="apex"
        elif t==SOC and d==2:
            special[int(j)]="wedge"
        elif t==EXP and not deg[j+1] and p.b[j+1]==0.:
            special[int(j)]="closure"
    if not special:
        return None
    from scipy import sparse
    old,new,val,kinds,apex,closure=[],[],[],[],[],[]
    off=0

    def add(tag, dim, i, j, weights, size):
        nonlocal off
        old.append(np.asarray(i,dtype=np.int32))
        new.append(np.asarray(j,dtype=np.int32)+off)
        val.append(np.asarray(weights,dtype=float))
        kinds.append((tag,dim))
        off+=size

    for t,j,d,*_ in p.blocks:
        mode=special.get(int(j))
        if mode=="apex":
            r=np.arange(d-1,dtype=np.int32)
            add(ZERO,d-1,j+1+r,r,np.ones(d-1),d-1)
            apex.append((int(j),int(d)))
        elif mode=="wedge":
            add(NONNEG,2,[j,j+1,j,j+1],[0,0,1,1],[1/ROOT2,1/ROOT2,1/ROOT2,-1/ROOT2],2)
        elif mode=="closure":
            add(NONNEG,2,[j,j+2],[0,1],[-1.,1.],2)
            closure.append(int(j))
        else:
            r=np.arange(d,dtype=np.int32)
            add(t,d,j+r,r,np.ones(d),d)
    T=sparse.csc_matrix((np.concatenate(val),(np.concatenate(new),np.concatenate(old))),shape=(off,p.m))
    A=(T@p.A.scipy()).tocsc()
    A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
    red=Problem(p.P,p.q,Matrix(A.data,A.indices,A.indptr,A.shape,canonical=True),
                np.ascontiguousarray(T@p.b),kinds)
    log("fixed cone faces reduced:",len(special),level=2)

    def lift(result):
        if not result:
            return None
        st=result["status"]
        if st=="dual_infeasible":
            return p.certificate_d(result["x"],T.T@result["s"])
        if st not in ("solved","primal_infeasible"):
            return None
        z=np.ascontiguousarray(T.T@result["z"])
        for j,d in apex:
            v=z[j+1:j+d]
            vscale=norm(v)
            z[j]=vscale*np.linalg.norm(v/vscale) if vscale else 0.
        total=max(1,len(closure))
        for j in closure:
            u=-z[j]
            if u>0.:
                if z[j+2]<=0.:
                    z[j+2]=2e-13/(total*(1+max(abs(p.b[j+2]),p.a)))
                z[j+1]=u*(np.log(u)-np.log(z[j+2])-1.)
            else:
                z[j+1]=0.
        if st=="primal_infeasible":
            return p.certificate_p(z)
        return p.verify(result["x"],np.ascontiguousarray(T.T@result["s"]),z)
    return red,lift
