"""Newton systems. Large semidefinite blocks are eliminated by congruence."""
import math
from time import perf_counter

import numpy as np
from scipy import linalg, sparse
from scipy.linalg import lapack
from scipy.sparse.linalg import splu

from problem import I, V, D, ZERO, NONNEG, SOC, EXP, PSD, ROOT2, bind, ip, norm, log


cone_scale = bind("cone_scale", [I, V, V, V, D, I, V, V], I)
cone_corr = bind("cone_correct", [I, V, V, V, V, V, V, V, D, D, D, V])
cone_hprod = bind("cone_hprod", [I, V, V, V, V])
psd_gram = bind("psd_gram_sparse", [I, I, V, V, V, V, V, V, V, V])
psd_diag = bind("psd_gram_diag", [I,I,V,V,V,V,V,V,V,V])
scatter_add = bind("scatter_add", [I, V, V, V])


class PsdBlock:
    def __init__(self, A, sl, enc, eliminate, indirect=False):
        self.sl, self.enc, self.eliminate = sl, enc, eliminate
        self.width = sl.stop-sl.start
        self.d = d = enc.d
        self.lam = np.ones(d)
        self.R = self.Ri = self.B = self.Bi = np.eye(d)
        self.pair_offsets = None
        self.diag = np.diag_indices(d)
        self.correction = np.empty((d,d))
        if eliminate:
            self.cols = np.flatnonzero(np.diff(A.indptr)).astype(np.int32)
            self.A = A[:, self.cols]
            self.At = self.A.T
            nc = len(self.cols)
            self.weights = np.where(enc.diag, 1/ROOT2, 1.)
            if indirect:
                return
            self.gs = np.empty((nc,nc))
            nz = self.A.nnz
            direct = nz*nz <= 2e7 or nz*nz <= .17 * (d*d*d*nc + self.width*nc*nc)
            self.sparse_gram = direct or nc*self.width > 7_000_000
            if not self.sparse_gram:
                self.A_dense = self.enc.batch_mat(self.A.toarray(order="F").T)
            self.pretri = None
        else:
            self.fac = np.where(enc.diag, 1/ROOT2, 1.)

    def initialize(self, s, z):
        for v in (s,z):
            a = self.enc.mat(v[self.sl])
            lam = linalg.eigvalsh(a, subset_by_index=(0,0), check_finite=False)[0]
            if lam < 1.:
                v[self.sl][self.enc.diag] += 1.-lam

    def scaling(self, s, z, method=0):
        S, Z = self.enc.mat(s[self.sl]), self.enc.mat(z[self.sl])
        ls = linalg.cholesky(S, lower=True, overwrite_a=True, check_finite=False)
        lz = linalg.cholesky(Z, lower=True, overwrite_a=True, check_finite=False)
        u, lam, vh = linalg.svd(lz.T @ ls, check_finite=False, overwrite_a=True,
                                lapack_driver="gesdd" if self.d >= 20 else "gesvd")
        rt = np.sqrt(lam)
        self.lam = lam
        self.ilam = 1/rt
        self.R = (ls @ vh.T) / rt
        self.Ri = (u.T @ lz.T) / rt[:,None]
        self.B = np.ascontiguousarray(self.R @ self.R.T)
        self.Bi = np.ascontiguousarray(self.Ri.T @ self.Ri)
        self.dens = (lam[:,None]+lam)
        return np.isfinite(lam).all() and lam[-1] > 0.

    def apply(self, v, inverse=False):
        R = self.Ri.T if inverse else self.R
        return self.enc.vec(R @ (R.T @ self.enc.mat(v) @ R) @ R.T)

    def gram(self, initial=False):
        if self.eliminate:
            if initial:
                if self.pretri is None:
                    self.pretri = (self.At @ self.A).toarray()
                return self.pretri
            if self.sparse_gram:
                enc, a = self.enc, self.A
                psd_gram(len(self.cols), self.d, ip(a.indices), ip(a.indptr), ip(a.data),
                         ip(enc.row), ip(enc.col), ip(self.weights), ip(self.Bi), ip(self.gs))
                return self.gs
            U = self.Ri @ self.A_dense @ self.Ri.T
            v = np.ascontiguousarray(self.enc.batch_vec(U))
            return v @ v.T
        if initial:
            return np.eye(self.width)
        r, c, B = self.enc.row, self.enc.col, self.B
        return (B[np.ix_(r,r)]*B[np.ix_(c,c)] + B[np.ix_(r,c)]*B[np.ix_(c,r)]) * (
            self.fac[:,None]*self.fac)

    def corrections(self, ds, dz, smu, weight):
        a = self.Ri @ self.enc.mat(ds[self.sl]) @ self.Ri.T
        b = self.R.T @ self.enc.mat(dz[self.sl]) @ self.R
        M = a @ b
        v = weight*(M+M.T)/self.dens
        v[self.diag] -= smu / self.lam
        return self.enc.vec(self.R @ v @ self.R.T)

    def step(self, ds, dz, step):
        L, R = self.Ri * self.ilam[:,None], self.R * self.ilam
        t = L @ self.enc.mat(ds[self.sl]) @ L.T
        u = R.T @ self.enc.mat(dz[self.sl]) @ R
        for k, S in enumerate((t,u)):
            v = linalg.eigvalsh(S, subset_by_index=(0,0), overwrite_a=True, check_finite=False)[0]
            if v*step[k] < -1:
                step[k] = -1/v


class NewtonSystem:
    def __init__(self, q, P, A, b, problem, sparse_soc=2, psd_preference="auto"):
        n, m = len(q), len(b)
        self.A, self.P, self.q, self.b = A, P, q, b
        self.n, self.m = n, m
        self.Atr = A.T
        self.psd = []
        self.blocks = problem.blocks.copy()
        self.blocks[(self.blocks[:,0] == PSD) & (self.blocks[:,2] == 1),0] = NONNEG
        self.psd_aug = []
        self.psd_red = []
        keep = np.ones(m,dtype=bool)
        for sl, enc in problem.psd:
            if enc.d == 1:
                continue
            a = A[sl, :]
            nc = np.count_nonzero(np.diff(a.indptr))
            width = sl.stop-sl.start
            eliminate = (width >= min(nc+3, 75) and nc <= 3500) or width > 2100
            if psd_preference == "full" and width <= 1500:
                eliminate = False
            elif psd_preference == "reduced" and nc <= 3500:
                eliminate = True
            if eliminate and (nc > 3600 or (a.nnz > 14000 and nc*width > 10_000_000)):
                raise ValueError("semidefinite Schur complement exceeds resource budget")
            block = PsdBlock(a, sl, enc, eliminate)
            self.psd.append(block)
            if eliminate:
                self.psd_red.append(block)
                keep[sl] = False
            else:
                self.psd_aug.append(block)
        self.keep = np.flatnonzero(keep).astype(np.int32)
        # Use None instead of an index array on the common, uncondensed path.
        if len(self.keep) == m:
            self.keep = slice(None)
            self.Akeep = A
        else:
            self.Akeep = A[self.keep, :]
        nk = int(np.count_nonzero(keep))
        azi = n + np.cumsum(keep, dtype=np.int32)-1
        soff, aux = 0, n+nk
        self.ncore = aux
        ax = np.sum((self.blocks[:,0] == SOC) & (self.blocks[:,2] >= sparse_soc))
        N = aux+2*int(ax)
        self.N = N
        signed = np.ones(N)
        signed[n:n+nk] = -1
        self.signed = signed
        vi = np.arange(N,dtype=np.int32)
        self.vr = vi
        row = [vi]
        col = [vi]
        p = P.tocoo()
        a = self.Akeep.tocoo()
        row.extend((p.row,a.col,n+a.row))
        col.extend((p.col,n+a.row,a.col))
        h_idx, h_initial, h_sign, hrow, hcol = [], [], [], [], []
        aux_pairs = []
        for blk in self.blocks:
            kind,j,nr = map(int,blk[:3])
            k = azi[j]
            blk[3] = soff
            if kind == ZERO or kind == PSD:
                continue
            vi = np.arange(k,k+nr,dtype=np.int32)
            if kind == NONNEG:
                hrow.append(vi)
                hcol.append(vi)
                h_idx.append(np.arange(soff,soff+nr,dtype=np.int32))
                h_initial.append(np.ones(nr))
                h_sign.append(-np.ones(nr))
                soff += nr
            elif kind == SOC and nr >= sparse_soc:
                blk[4] = 1
                hrow.extend((vi,vi,np.full(nr,aux,np.int32),vi,np.full(nr,aux+1,np.int32)))
                hcol.extend((vi,np.full(nr,aux,np.int32),vi,np.full(nr,aux+1,np.int32),vi))
                u = np.arange(soff+nr,soff+2*nr,dtype=np.int32)
                v = np.arange(soff+2*nr,soff+3*nr,dtype=np.int32)
                h_idx.extend((np.arange(soff,soff+nr,dtype=np.int32),u,u,v,v))
                h_initial.extend((np.ones(nr),np.zeros(4*nr)))
                h_sign.extend((-np.ones(nr),np.ones(4*nr)))
                soff += 3*nr+1
                signed[aux+1] = -1
                aux_pairs.extend((aux,aux+1))
                aux += 2
            else:
                hrow.append(np.repeat(vi,nr))
                hcol.append(np.tile(vi,nr))
                h_idx.append(np.arange(soff,soff+nr*nr,dtype=np.int32))
                h_initial.append(np.eye(nr).ravel())
                h_sign.append(-np.ones(nr*nr))
                soff += nr*nr
        self.H0 = np.zeros(max(soff,1))
        self.w = np.zeros(m)
        self.h_init = np.concatenate(h_initial) if h_initial else np.empty(0)
        self.h_sign = np.concatenate(h_sign) if h_sign else np.empty(0)
        self.h_idx = np.concatenate(h_idx) if h_idx else np.empty(0,dtype=np.int32)
        self.nH = len(self.h_idx)
        row.extend(hrow)
        col.extend(hcol)
        base_len = N + P.nnz + 2 * a.nnz
        for block in self.psd:
            vi = block.cols if block.eliminate else np.arange(azi[block.sl.start],
                                                                azi[block.sl.start]+block.width)
            row.append(np.repeat(vi,len(vi)))
            col.append(np.tile(vi,len(vi)))
        in_row = np.concatenate(row).astype(np.int32, copy=False)
        in_col = np.concatenate(col).astype(np.int64, copy=False)
        coord = in_col * N + in_row
        del in_row, in_col, row, col
        coords, index = np.unique(coord, return_inverse=True)
        del coord
        index = index.astype(np.int32,copy=False)
        diag0 = np.zeros(N)
        if aux_pairs:
            diag0[aux_pairs] = signed[aux_pairs]
        self.diag_ind = index[:N]
        self.base = np.bincount(index[:base_len], weights=np.r_[diag0, p.data,a.data,a.data], minlength=len(coords))
        self.h_ind = index[base_len:base_len+self.nH]
        off = base_len+self.nH
        for block in self.psd:
            v = len(block.cols) if block.eliminate else block.width
            block.pair_offsets = index[off:off+v*v]
            off += v*v
        self.indices = (coords % N).astype(np.int32)
        self.cols = (coords // N).astype(np.int32)
        self.indptr = np.r_[0,np.cumsum(np.bincount(self.cols,minlength=N))].astype(np.int32)
        self.values = self.base.copy()
        self.K = sparse.csc_matrix((self.values,self.indices,self.indptr), shape=(N,N))
        self.kind = "dense" if (N<=120 or (N<=1450 and len(coords)>.20*N*N)) else "sparse"
        self.iperm = self.perm = None
        self.reg = 3e-12
        self.smult = 1.
        self._factor = None
        log("KKT size, nnz, backend:", N, len(coords), self.kind, level=2)

    def update(self, s, z, mu, mode, initial=False):
        if not initial:
            if not cone_scale(len(self.blocks), ip(self.blocks), ip(s), ip(z), mu, mode, ip(self.H0), ip(self.w)):
                return False
            for psd in self.psd:
                if not psd.scaling(s, z):
                    return False
        values = self.values
        values[:] = self.base
        if self.nH:
            values[self.h_ind] += self.h_sign * (self.h_init if initial else self.H0[self.h_idx])
        off = self.n
        if initial:
            iz = self.diag_ind[off:self.ncore]
            # A regularized least squares system for the initial point.
            init_diag = values[iz]
            values[iz] = np.where(init_diag == 0., -1., init_diag)
        for blk in self.psd:
            gram = blk.gram(initial=initial)
            if not blk.eliminate:
                if initial:
                    # Its diagonal was already set in the least squares system.
                    continue
                gram = -gram
            d = blk.pair_offsets
            gram=np.ascontiguousarray(gram)
            scatter_add(len(d),ip(values),ip(d),ip(gram))
        if not np.isfinite(values).all():
            return False
        d = np.sqrt(1. / np.maximum(np.abs(values[self.diag_ind]), 1.))
        self.d = d
        argv = values * d[self.indices]*d[self.cols]
        if self.kind == "dense":
            L = np.zeros((self.N,self.N), order="F")
            L[self.indices,self.cols] = argv
            L[self.vr,self.vr] += self.reg*self.signed
            pure = self.N == self.n
            fac, info = lapack.dpotrf(L,lower=True,clean=False,overwrite_a=False) if pure else (None,1)
            if info == 0:
                self._factor = lambda x: lapack.dpotrs(fac, x, lower=True, overwrite_b=True)[0]
                return True
            fac, piv, info = lapack.dsytrf(L, lower=True, lwork=self.N*64, overwrite_a=True)
            if info != 0:
                return False
            self._factor = lambda x: lapack.dsytrs(fac, piv, x, lower=True, overwrite_b=True)[0]
        else:
            argv[self.diag_ind] += self.reg*self.signed
            pivot = .01
            if self.perm is None:
                k = sparse.csc_matrix((argv,self.indices,self.indptr), shape=self.K.shape)
                F = splu(k, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=pivot,
                         options={"SymmetricMode":True})
                if self.N>300:
                    self.perm = np.argsort(F.perm_c)
                    self.iperm = F.perm_c
                    # Prepare the permuted sparse structure and map once.
                    c = self.iperm[self.cols].astype(np.int64)*self.N+self.iperm[self.indices]
                    self.perm_data = np.argsort(c).astype(np.int32)
                    self.perm_ind = (c[self.perm_data] % self.N).astype(np.int32)
                    self.perm_ptr = np.r_[0,np.cumsum(np.bincount(c//self.N,minlength=self.N))].astype(np.int32)
                self._factor = F.solve
            else:
                k = sparse.csc_matrix((argv[self.perm_data],self.perm_ind,self.perm_ptr), shape=self.K.shape)
                F = splu(k, permc_spec="NATURAL", diag_pivot_thresh=pivot,
                         options={"SymmetricMode":True})
                self._factor = lambda x: F.solve(x[self.perm])[self.iperm]
        return True

    def hprod(self, z):
        v = np.empty_like(z)
        cone_hprod(len(self.blocks), ip(self.blocks), ip(self.H0), ip(z), ip(v))
        for psd in self.psd:
            v[psd.sl] = psd.apply(z[psd.sl])
        return v

    def solve_core(self, rhs, refine=3):
        d, f = self.d, self._factor
        v = f(rhs*d)*d
        if refine:
            old = np.inf
            bnorm = 1+norm(rhs)
            for _ in range(refine):
                r = rhs-self.K@v
                err = norm(r)
                if err <= 5e-14*bnorm or err >= old*.7:
                    break
                old = err
                vv = v+f(r*d)*d
                rr = rhs-self.K@vv
                if norm(rr) >= err*.95:
                    break
                v = vv
        return v

    def _solve(self, p, z, initial=False, refine=3):
        b = np.zeros(self.N)
        b[:self.n] = p
        b[self.n:self.ncore] = z[self.keep]
        for blk in self.psd_red:
            v = z[blk.sl]
            bz = blk.At @ (v if initial else blk.apply(v, inverse=True))
            b[blk.cols] += bz
        sol = self.solve_core(b, refine=refine)
        x = sol[:self.n]
        y = np.empty_like(z)
        y[self.keep] = sol[self.n:self.ncore]
        for blk in self.psd_red:
            v = blk.A @ x[blk.cols] - z[blk.sl]
            y[blk.sl] = v if initial else blk.apply(v, inverse=True)
        return x,y

    def solve(self, p, z, initial=False, refine=3):
        x,y = self._solve(p,z,initial,refine)
        if self.psd_red and not initial and refine:
            rp = p - (self.P@x+self.Atr@y)
            ry = z - self.A@x + self.hprod(y)
            err = max(norm(rp),norm(ry))
            bn = 1+max(norm(p),norm(z))
            for _ in range(2):
                if err <= 2e-12*bn:
                    break
                xc,yc = self._solve(rp,ry,False,1)
                xx,yy = x+xc,y+yc
                rr = p-(self.P@xx+self.Atr@yy)
                rz = z-self.A@xx+self.hprod(yy)
                ee = max(norm(rr),norm(rz))
                if not ee < .85*err:
                    break
                err, x,y,rp,ry = ee, xx,yy,rr,rz
        return x,y

    def correction(self, s, z, ds, dz, smu, weight, exp_weight):
        v = np.zeros_like(s)
        cone_corr(len(self.blocks),ip(self.blocks),ip(s),ip(z),ip(self.w),ip(self.H0),
                  ip(ds),ip(dz),smu,weight,exp_weight,ip(v))
        for blk in self.psd:
            v[blk.sl] = s[blk.sl]+blk.corrections(ds,dz,smu,weight)
        return v


class IndirectPSD:
    """Use a regularized matrix-free SDP Schur operator when fill is too large."""
    def __init__(self,q,P,A,b,problem,end):
        from scipy.sparse.linalg import LinearOperator,cg
        if (any(c not in (NONNEG,PSD) for c,_ in problem.spec) or
                q.size>120000 or any(enc.d>330 for _,enc in problem.psd)):
            raise ValueError("matrix-free SDP outside resource guards")
        self.A,self.Atr,self.P,self.q,self.b=A,A.T,P,q,b
        self.n,self.m=len(q),len(b)
        self.Pdiag=P.diagonal()
        self.end=end
        self.cg,self.Operator=cg,LinearOperator
        self.blocks=problem.blocks.copy()
        self.blocks[(self.blocks[:,0]==PSD)&(self.blocks[:,2]==1),0]=NONNEG
        self.psd=[]
        linear=np.ones(self.m,dtype=bool)
        for sl,enc in problem.psd:
            if enc.d>1:
                self.psd.append(PsdBlock(A[sl,:],sl,enc,True,indirect=True))
                linear[sl]=False
        self.lin=np.flatnonzero(linear)
        self.L=A[self.lin,:]
        self.LT=self.L.T
        self.Lsq=self.LT.power(2)
        self.init=True
        log("matrix-free PSD Schur system",self.n,level=2)

    def update(self,s,z,mu,mode,initial=False):
        self.init=initial
        self.inverse=np.ones(len(self.lin)) if initial else z[self.lin]/s[self.lin]
        if not np.isfinite(self.inverse).all() or np.min(self.inverse,initial=1.)<=0.:
            return False
        diag=self.Pdiag+self.Lsq@self.inverse
        basis=[]
        for f in self.psd:
            if initial:
                diag[f.cols]+=np.asarray(f.A.power(2).sum(axis=0)).ravel()
                continue
            if not f.scaling(s,z):
                return False
            d=np.empty(len(f.cols))
            a,e=f.A,f.enc
            psd_diag(len(f.cols),f.d,ip(a.indptr),ip(a.indices),ip(a.data),
                     ip(e.row),ip(e.col),ip(f.weights),ip(f.Bi),ip(d))
            diag[f.cols]+=d
            if self.n<33000 and len(basis)<24:
                w,U=linalg.eigh(f.Bi,subset_by_index=(max(0,f.d-9),f.d-1),check_finite=False)
                mx=max(w[-1],1e-28)
                if w[0]<.04*mx:
                    w,U=w[::-1],U[:,::-1]
                    C=sorted(((w[i]*w[j],i,j) for i in range(len(w)) for j in range(i+1)),reverse=True)
                    for val,i,j in C[:min(12,24-len(basis))]:
                        if val<1e-4*mx*mx:
                            break
                        Y=np.outer(U[:,i],U[:,j])
                        Y=Y if i==j else (Y+Y.T)/ROOT2
                        u=np.zeros(self.n)
                        u[f.cols]=(f.At@e.vec(Y))*np.sqrt(val)
                        basis.append(u)
        self.reg=1.2e-11*np.maximum(1.,diag)
        if basis:
            U=np.stack(basis,axis=1)
            d=np.maximum(diag-np.einsum("ij,ij->i",U,U),5e-4*diag)+self.reg
            dv=1/d
            B=dv[:,None]*U
            F=linalg.cho_factor(np.eye(U.shape[1])+B.T@U,check_finite=False)
            pre=lambda x: dv*x-B@linalg.cho_solve(F,B.T@x,check_finite=False)
        else:
            dv=1/(diag+self.reg)
            pre=lambda x: dv*x
        self.M=self.Operator((self.n,self.n),matvec=pre,dtype=float)
        self.G=self.Operator((self.n,self.n),matvec=self.multiply,dtype=float)
        return True

    def multiply(self,x):
        if perf_counter()>self.end:
            raise RuntimeError("matrix-free iteration time guard")
        b=self.P@x+self.reg*x+self.LT@(self.inverse*(self.L@x))
        for f in self.psd:
            u=f.A@x[f.cols]
            b[f.cols]+=f.At@(u if self.init else f.apply(u,inverse=True))
        return b

    def solve(self,p,z,initial=False,refine=3):
        b=p+self.LT@(self.inverse*z[self.lin])
        for f in self.psd:
            u=z[f.sl]
            b[f.cols]+=f.At@(u if initial else f.apply(u,inverse=True))
        x,_=self.cg(self.G,b,M=self.M,rtol=7e-11,atol=1e-13,maxiter=180)
        y=np.empty_like(z)
        y[self.lin]=self.inverse*(self.L@x-z[self.lin])
        for f in self.psd:
            u=f.A@x[f.cols]-z[f.sl]
            y[f.sl]=u if initial else f.apply(u,inverse=True)
        return x,y

    def hprod(self,z):
        y=np.empty_like(z)
        y[self.lin]=z[self.lin]/self.inverse
        for f in self.psd:
            y[f.sl]=f.apply(z[f.sl])
        return y

    def correction(self,s,z,ds,dz,smu,weight,exp_weight):
        v=np.empty_like(s)
        j=self.lin
        v[j]=s[j]+(weight*ds[j]*dz[j]-smu)/z[j]
        for f in self.psd:
            v[f.sl]=s[f.sl]+f.corrections(ds,dz,smu,weight)
        return v
