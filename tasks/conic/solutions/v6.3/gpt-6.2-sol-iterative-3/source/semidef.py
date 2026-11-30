"""Structure-preserving presolve for semidefinite constraints."""
from time import perf_counter

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components

from problem import Matrix, MatrixEncoding, Problem, ZERO, NONNEG, SOC, PSD, ROOT2, norm, log, bind, ip, I,V


_svec_mul = bind("psd_times_dense", [I,I,I,V,V,V,V,V,V,V,V])


def solve_projection(p):
    # A scalar multiple of the Frobenius norm on each matrix slack.
    if (p.n!=p.m or p.A.nnz!=p.n or not p.n or any(t!=PSD for t,_ in p.spec)
            or np.any(np.diff(p.A.indptr)!=1) or
            np.any(np.bincount(p.A.indices,minlength=p.m)!=1)):
        return None
    d=p.P.diagonal()
    if p.P.nnz!=np.count_nonzero(d):
        return None
    coef,grad,curv=(np.empty(p.m) for _ in range(3))
    coef[p.A.indices]=p.A.data
    grad[p.A.indices]=p.q/p.A.data
    curv[p.A.indices]=d/p.A.data/p.A.data
    s=np.zeros(p.m); z=np.zeros(p.m)
    for sl,enc in p.psd:
        v=curv[sl]
        L=float(np.max(v,initial=0.))
        if L==0.:
            C=enc.mat(-grad[sl])
            w,U=linalg.eigh(C,subset_by_index=(0,0),check_finite=False)
            if w[0]<0.:
                a=np.zeros(p.m)
                a[sl]=enc.vec(U@U.T)
                cert=p.certificate_d((-a/coef)[p.A.indices],a)
                if cert:
                    return cert
            z[sl]=-grad[sl]
            continue
        if np.min(v)<L*(1.-4e-14):
            return None
        Y=enc.mat(p.b[sl]+grad[sl]/L)
        w,U=linalg.eigh(Y,check_finite=False)
        s[sl]=enc.vec((U*np.maximum(w,0.))@U.T)
        z[sl]=L*enc.vec((U*np.maximum(-w,0.))@U.T)
    return p.verify(((p.b-s)/coef)[p.A.indices],s,z)


def solve_line(p):
    if p.n != 1 or any(t not in (ZERO, NONNEG, PSD) for t,_ in p.spec):
        return None
    c = -(p.A @ np.ones(1))
    lo, hi = -np.inf, np.inf
    ray_l, ray_u = None, None
    for blk in p.blocks:
        t,j,d = map(int,blk[:3])
        if t == PSD and d > 1:
            continue
        for r in range(j,j+d):
            a, b = -c[r], p.b[r]
            if not a:
                if b < 0 or (b != 0 and t == ZERO):
                    z = np.zeros(p.m)
                    z[r] = -np.sign(b) if t == ZERO else 1.
                    return p.certificate_p(z)
                continue
            v = b/a
            if (a>0 or t==ZERO) and v<hi:
                hi,ray_u = v,(r,np.array([1.]),a)
            if (a<0 or t==ZERO) and v>lo:
                lo,ray_l = v,(r,np.array([1.]),a)
    for sl,enc in p.psd:
        if enc.d==1:
            continue
        C, B = enc.mat(c[sl]),enc.mat(p.b[sl])
        if not norm(c[sl]):
            w,V = linalg.eigh(B,subset_by_index=(0,0),check_finite=False)
            if w[0]<0.:
                z=np.zeros(p.m)
                z[sl]=enc.vec(V@V.T)
                r=p.certificate_p(z)
                if r:
                    return r
            continue
        for side in (1.,-1.):
            try:
                w,V = linalg.eigh(B,side*C,subset_by_index=(0,0),check_finite=False,driver="gvx")
            except (ValueError,linalg.LinAlgError):
                continue
            z = enc.vec(V@V.T)
            a = float(-c[sl]@z)
            if side>0 and -w[0]>lo:
                lo,ray_l=-w[0],(sl.start,z,a)
            elif side<0 and w[0]<hi:
                hi,ray_u=w[0],(sl.start,z,a)
            break
        else:
            return None
    if lo>hi:
        if ray_l is None or ray_u is None:
            return None
        zl,zu=np.zeros(p.m),np.zeros(p.m)
        for v, ray in ((zl,ray_l),(zu,ray_u)):
            j,z,a=ray
            v[j:j+len(z)]=z/abs(a)
        return p.certificate_p(zl+zu) if ray_l[2]*ray_u[2]<0 else None
    q, d = p.q[0], float(p.P.diagonal()[0])
    x=-q/d if d>0 else lo if q>0 else hi if q<0 else 0.
    x=float(np.clip(x,lo,hi))
    if not np.isfinite(x):
        return p.certificate_d(np.array([-np.sign(q)]))
    z=np.zeros(p.m)
    g=d*x+q
    a = ray_l if g>0 else ray_u
    if a is not None and g and ((x==lo and g>0) or (x==hi and g<0)):
        j,v,grad=a
        z[j:j+len(v)] = (-g/grad)*v
    return p.verify(np.array([x]),None,z)


class Reduction:
    def __init__(self,p,T,cones,faces):
        self.orig,self.T,self.faces=p,T,faces
        mat=(T@p.A.scipy()).tocsc()
        mat.sum_duplicates(); mat.eliminate_zeros(); mat.sort_indices()
        self.problem=Problem(p.P,p.q,Matrix(mat.data,mat.indices,mat.indptr,mat.shape,canonical=True),
                             np.ascontiguousarray(T@p.b),cones)

    def lift(self,result):
        p=self.orig
        if not result:
            return None
        status=result["status"]
        if status=="dual_infeasible":
            return p.certificate_d(result["x"])
        if status not in ("solved","primal_infeasible"):
            return None
        z0=np.ascontiguousarray(self.T.T@result["z"])
        if status=="solved":
            x=result["x"]
            s=p.b-p.A@x
            # The omitted rows of a zero-diagonal face must be zero in
            # the slack. Preserve the affine residual independently.
            for sl,enc,sub,removed in self.faces:
                s[sl][removed[enc.row] | removed[enc.col]]=0.
            verify=lambda z: p.verify(x,s,z)
        else:
            verify=p.certificate_p
        a=verify(z0)
        if a:
            return a
        for small in (2e-13,2e-11,1e-10,1e-9):
            z=z0.copy()
            for sl,enc,sub,removed in self.faces:
                M=enc.mat(z[sl])
                dead=np.flatnonzero(removed)
                if len(sub):
                    U=M[np.ix_(sub,sub)]
                    lam=linalg.eigvalsh(U,subset_by_index=(0,0),check_finite=False)[0]
                    floor=small*max(1.,norm(U))
                    delta=max(floor,floor-lam)
                    M[sub,sub]+=delta
                    L=max(floor,lam+delta)
                else:
                    L=1.
                C=M[np.ix_(dead,sub)]
                G=M[np.ix_(dead,dead)]
                mx=max(1.,np.max(np.sum(np.abs(G),axis=0),initial=0.))
                M[dead,dead]+=2*(mx+float(np.sum(C*C))/L)
                z[sl]=enc.vec(M)
            a=verify(z)
            if a:
                return a
        return None


def reduce_psd(p):
    if not p.psd or p.m>2_500_000:
        return None,None
    counts=np.bincount(p.A.indices,minlength=p.m)
    src,dst,coef,cones,faces=[],[],[],[],[]
    old=0
    new=0
    changed=False
    encoding=iter(p.psd)

    def append(tag,dim,ix):
        nonlocal new
        ix=np.asarray(ix,dtype=np.int32)
        n=len(ix)
        if n==0:
            return
        src.append(ix)
        dst.append(np.arange(new,new+n,dtype=np.int32))
        coef.append(np.ones(n))
        cones.append((tag,dim))
        new+=n

    for t,d in p.spec:
        if t!=PSD:
            append(t,d,np.arange(old,old+d,dtype=np.int32))
            old+=d
            continue
        sl,enc=next(encoding)
        w=sl.stop-sl.start
        old+=w
        active=(counts[sl]!=0) | (p.b[sl]!=0.)
        if not np.any(counts[sl]):
            if not np.any(active):
                changed=True
                continue
            B=enc.mat(p.b[sl])
            eig,Q=linalg.eigh(B,subset_by_index=(0,0),check_finite=False)
            if eig[0]<0.:
                z=np.zeros(p.m); z[sl]=enc.vec(Q@Q.T)
                ans=p.certificate_p(z)
                if ans:
                    return None,ans
                if eig[0]<-1e-10*max(1.,norm(B)):
                    return None,None
            changed=True
            continue
        removed=~active[enc.diag]
        live=np.flatnonzero(~removed)
        if np.any(removed):
            ix=active & (removed[enc.row] | removed[enc.col])
            j=np.flatnonzero(ix)
            append(ZERO,len(j),sl.start+j)
            faces.append((sl,enc,live,removed))
            changed=True
        if not len(live):
            continue
        retains=active & ~(removed[enc.row] | removed[enc.col]) & ~enc.diag
        E=sparse.csr_matrix((np.ones(np.count_nonzero(retains)),(enc.row[retains],enc.col[retains])),shape=(d,d))
        nc,lab=connected_components(E,directed=False)
        labs=lab[live]
        changed |= np.min(labs)!=np.max(labs) or d<=2
        for k in np.unique(labs):
            J=live[labs==k]
            k=len(J)
            if k==1:
                append(NONNEG,1,sl.start+J*(J+3)//2)
            elif k==2:
                a,b=J
                aa=sl.start+a*(a+3)//2
                bb=sl.start+b*(b+3)//2
                ab=sl.start+b*(b+1)//2+a
                # Orthogonal map: ((aa+bb)/sqrt(2), (aa-bb)/sqrt(2), ab).
                dst.append(np.array([new,new,new+1,new+1,new+2],np.int32))
                src.append(np.array([aa,bb,aa,bb,ab],np.int32))
                coef.append(np.array([1/ROOT2,1/ROOT2,1/ROOT2,-1/ROOT2,1.]))
                cones.append((SOC,3)); new+=3
            else:
                j=np.repeat(np.arange(k),np.arange(1,k+1))
                i=J[np.arange(len(j))-j*(j+1)//2]; j=J[j]
                append(PSD,k,sl.start+j*(j+1)//2+i)
    if not changed:
        return None,None
    T=sparse.csc_matrix((np.concatenate(coef),(np.concatenate(dst),np.concatenate(src))),
                         shape=(new,p.m)) if new else sparse.csc_matrix((0,p.m))
    log("PSD reduction:",p.m,"->",new,"rows",len(faces),"zero-diagonal faces",level=2)
    return Reduction(p,T,cones,faces),None


class RankFace:
    def __init__(self, A, sl, enc, s, z, threshold):
        S, Z = enc.mat(s[sl]),enc.mat(z[sl])
        w, U = linalg.eigh(S,check_finite=False)
        dual = np.sum(U*(Z@U),axis=0)
        sw,zw = max(1e-8,w[-1]),max(1e-9,norm(Z))
        active = (w<=threshold*sw) | ((w<=4e-3*sw) & (dual>.05*zw) & (dual/zw>4*w/sw))
        self.U, self.V = U[:,~active],U[:,active]
        self.sl,self.enc = sl,enc
        self.nnull = r = self.V.shape[1]
        self.width = r*(r+1)//2
        if r==0:
            return
        A0=A[sl,:]
        self.cols=np.flatnonzero(np.diff(A0.indptr))
        self.A=A0[:,self.cols]
        self.low=MatrixEncoding(r)
        self.mulout=np.empty((len(self.cols),enc.d,r)) if len(self.cols)*enc.d*r<=7_000_000 else None
        self.dual=self.low.vec(self.V.T@Z@self.V)

    def terms(self, s, z, y):
        S=self.enc.mat(s[self.sl])
        U,V=self.U,self.V
        r=self.nnull
        if not r:
            return None
        Y=self.low.mat(y)
        if U.shape[1]:
            US=U.T@S
            L=linalg.cholesky(US@U,lower=True,check_finite=False)
            D=US@V
            L0=linalg.solve_triangular(L,D,lower=True,check_finite=False)
            M=linalg.solve_triangular(L,L0,trans="T",lower=True,check_finite=False)
            W=V-U@M
            G=V.T@S@V-L0.T@L0
        else:
            W,G,L=V,V.T@S@V,None
        z[self.sl]=self.enc.vec(W@Y@W.T)
        W=np.ascontiguousarray(W)
        A=self.A
        AW=self.mulout
        _svec_mul(len(self.cols),self.enc.d,r,ip(A.indptr),ip(A.indices),ip(A.data),
                  ip(self.enc.row),ip(self.enc.col),ip(self.enc.ifactor),ip(W),ip(AW))
        J=self.low.batch_vec(W.T@AW)
        H=None
        if L is not None and len(self.cols):
            w,Vy=linalg.eigh(Y,check_finite=False)
            Yhalf=Vy*np.sqrt(np.maximum(0.,w))
            C=U.T@AW@Yhalf
            d=L.shape[0]
            C=linalg.solve_triangular(L,np.ascontiguousarray(C.transpose(1,0,2)).reshape(d,-1),
                                      lower=True,overwrite_b=True,check_finite=False)
            C=np.ascontiguousarray(C.reshape(d,len(self.cols),r).transpose(1,0,2)).reshape(len(self.cols),-1)
            H=2*(C@C.T)
        return self.low.vec(G), J, H


def polish_psd(p, candidate, seconds=.4):
    if (candidate is None or p.n>1150 or p.m>300_000 or
            any(t not in (ZERO,NONNEG,PSD) for t,_ in p.spec)):
        return None
    from ipm import scaling
    from scipy.linalg import lapack
    start=perf_counter()
    x0,s0,z0=candidate
    P,q,A,b,D,E,c=scaling(p,8)
    x=x0/D
    s=s0*E
    z=z0*E**-1*c
    if max(norm(P@x+q+A.T@z)/(1+norm(q)),norm(A@x+s-b)/(1+norm(b)))>6e-3:
        return None
    neg=p.eq.copy()
    zz=max(1e-9,norm(z))
    for kind,j,d,*_ in p.blocks:
        if kind==NONNEG:
            u=s[j:j+d]; v=z[j:j+d]
            neg[j:j+d]=(u<3e-5*np.maximum(1.,np.abs(b[j:j+d]))) & ((v>1e-8*zz) | (u<1e-10))
    I0=np.flatnonzero(neg)
    width=len(I0)
    if p.n+width>1550:
        return None
    J0=A[I0,:].toarray()
    Pd=P.toarray()
    for threshold in (7e-5,4e-7):
        if perf_counter()-start>seconds:
            break
        x=x0/D
        z=z0*c/E
        s=s0*E
        faces=[RankFace(A,sl,enc,s,z,threshold) for sl,enc in p.psd]
        if any(v.nnull and v.mulout is None for v in faces):
            continue
        N=p.n+width+sum(f.width for f in faces)
        if N>1550 or N==0:
            continue
        dy=np.r_[z[I0],*(f.dual for f in faces if f.nnull)]
        K=np.zeros((N,N),order="F")
        r0=np.empty(N)
        last=np.inf
        for k in range(8):
            if perf_counter()-start>seconds:
                break
            s=b-A@x
            z=np.zeros(p.m)
            z[I0]=dy[:width]
            H=K[:p.n,:p.n]
            H[:]=Pd
            J=K[p.n:,:p.n]
            J[:width,:]=J0
            r0[p.n:p.n+width]=s[I0]
            i=width
            try:
                for f in faces:
                    if not f.nnull:
                        continue
                    sl=slice(i,i+f.width)
                    r,J_b,H_b=f.terms(s,z,dy[sl])
                    J[sl,:]=0.
                    J[sl,f.cols]=J_b.T
                    r0[p.n+i:p.n+i+f.width]=r
                    if H_b is not None:
                        H[np.ix_(f.cols,f.cols)]+=H_b
                    i+=f.width
            except (linalg.LinAlgError,ValueError):
                break
            result=p.verify(D*x,s/E,E*z/c)
            if result:
                log("PSD face polishing passed after",k,"corrections",level=2)
                return result
            K[:p.n,p.n:]=J.T
            r0[:p.n]=-(P@x+q+J.T@dy)
            merit=norm(r0)
            if not np.isfinite(merit) or (k>2 and merit>last*.9999):
                break
            last=merit
            d=1/np.sqrt(np.maximum(1.,np.abs(K.diagonal())))
            M=np.asfortranarray(d[:,None]*K*d)
            a=M.ravel(order="F")[::N+1]
            a[:p.n]+=2e-11
            a[p.n:]-=2e-11
            F,piv,info=lapack.dsytrf(M,lower=True,lwork=N*64,overwrite_a=True)
            if info:
                break
            def lin(r):
                return d*lapack.dsytrs(F,piv,d*r,lower=True,overwrite_b=True)[0]
            v=lin(r0)
            for _ in range(4):
                rr=r0-K@v
                if norm(rr)<=2e-13*(1+merit):
                    break
                nv=v+lin(rr)
                if norm(r0-K@nv)>=norm(rr):
                    break
                v=nv
            if not np.isfinite(v).all():
                break
            ds=A@v[:p.n]
            t=1.
            for f in faces:
                if f.nnull and f.U.shape[1]:
                    u=f.U
                    ss=u.T@f.enc.mat(s[f.sl])@u
                    ww=u.T@f.enc.mat(ds[f.sl])@u
                    try:
                        fmax=linalg.eigvalsh(ww,ss,subset_by_index=(len(ss)-1,len(ss)-1),
                                            check_finite=False,driver="gvx")[0]
                        if fmax*t>.94:
                            t=.94/fmax
                    except linalg.LinAlgError:
                        t=min(t,.5)
            x+=t*v[:p.n]
            dy+=t*v[p.n:]
    return None
