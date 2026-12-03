"""Finite-difference structure discovery; all fitted components are optional."""

import itertools

import numpy as np
from scipy.linalg import eig


def differential(q, count=None, second=None):
    d = q.d
    if count is None:
        count = max(12,d+4)
    if second is None:
        second = 8 if d <= 3 else 6 if d<=5 else 5
    x = .004+.992*q.sobol(count)
    f = q(x)
    h = 7e-5
    eye = np.eye(d)
    ep = h*eye
    pm = np.stack([x[:,None,:]+ep, x[:,None,:]-ep])
    yp, ym = q(pm)
    grad = (yp-ym)/(2*h)
    ar, br = np.triu_indices(d,1)
    ii = np.arange(d)
    terms = ep[ar]+ep[br]
    yplus = q(x[:second,None,:]+terms)
    hess = np.empty((second,d,d))
    hess[:,ii,ii] = (yp+ym-2*f[:,None])[:second]/h**2
    hess[:,ar,br] = hess[:,br,ar] = (yplus - yp[:second,ar]-yp[:second,br]+ f[:second,None])/h**2
    gnorm = np.linalg.norm(grad,axis=1)
    norm = np.linalg.norm(hess.reshape(second,-1),axis=1)
    good = (gnorm<= max(35*np.median(gnorm),np.max(gnorm)*1e-10))
    goodh = (norm <= max(np.median(norm)*25, np.max(norm)*1e-9)) & good[:second]
    grad = grad[good]
    q.grad_data = pm[:,good],h
    if not len(grad):
        grad = np.zeros((1,d))
    return grad, hess[goodh], x, f


def joint_directions(h):
    k,r,_ = h.shape
    if k<3 or r<1:
        return None,1.
    if r==1:
        return np.ones((1,1)),0.
    mag=np.linalg.norm(h,axis=(1,2))
    tt=h/np.maximum(mag,.05*max(mag.max(),1e-30))[:,None,None]
    _,s,v=np.linalg.svd(tt.reshape(k,-1),full_matrices=False)
    if len(s)<r or s[r-1]<s[0]*5e-7:
        return None,1.
    if r<len(s) and s[r]/s[0]>.055:
        return None,1.
    hh=np.concatenate([v[:r].reshape(r,r,r),tt])
    best=None
    err=1.
    tz=tt.reshape(k,-1)
    for i,j in itertools.combinations(range(len(hh)),2):
        a,b=hh[i],hh[j]
        ea,vec=eig(b,a,check_finite=False)
        if not np.all(np.isfinite(ea)) or np.any(abs(ea.imag)>1e-10):
            continue
        v0=a@vec.real
        v0/=np.maximum(np.linalg.norm(v0,axis=0),1e-20)
        if np.linalg.svd(v0,compute_uv=False)[-1]<.035:
            continue
        M=(v0[:,None]*v0[None,:]).reshape(r*r,r)
        P=M@np.linalg.pinv(M)
        ee=np.linalg.norm(tz-tz@P)**2
        if ee<err*err:
            err,best=np.sqrt(ee),v0
    return best,float(err/np.sqrt(k))


def precise_hessians(q, u, count=7):
    d,r=u.shape
    x=.006+.988*q.sobol(count)
    diag=np.eye(r)
    ar,br=np.triu_indices(r,1)
    both=diag[ar]+diag[br]
    h=1.7e-4
    dr=np.column_stack([u,(u@both.T)])*h
    p=x[:,None,:]+dr.T
    m=x[:,None,:]-dr.T
    vf=q(x)
    yp,ym=q(np.stack([p,m]))
    combo=(yp+ym-2*vf[:,None])/h**2
    ans=np.zeros((count,r,r))
    ans[:,np.arange(r),np.arange(r)]=combo[:,:r]
    zz=(combo[:,r:]-combo[:,ar]-combo[:,br])*.5
    ans[:,ar,br]=ans[:,br,ar]=zz
    return ans


def candidates(grad, hess, known=(), limit=72):
    d = grad.shape[1]
    us,ss,vs = np.linalg.svd(grad,full_matrices=False)
    result = []
    priorities = []
    def add(v, p):
        n = np.linalg.norm(v)
        if n < 1e-30 or not np.isfinite(n):
            return
        v = np.real(v/n)
        v *= np.sign(v[np.argmax(abs(v))])
        if np.max(abs(v))>.99998:
            return
        result.append(v)
        priorities.append(p)
    s0 = max(ss[0],1e-30)
    fullrank = int(np.sum(ss > s0*2e-6))
    for v in known:
        add(v,2.0)
    for j,v in enumerate(vs[:fullrank]):
        add(v,1.12*ss[j]/s0)
    for j,v in enumerate(grad):
        add(v,.56*np.linalg.norm(v)/s0*np.sqrt(len(grad)))
    if len(hess):
        z,s,hbasis = np.linalg.svd(hess.reshape(len(hess),-1),full_matrices=False)
        h0 = max(s[0],1e-30)
        for h in hess:
            ev,eiv = np.linalg.eigh(h)
            ind = np.argsort(abs(ev))[::-1]
            for k in ind[:min(3,d)]:
                add(eiv[:,k],min(1.24,abs(ev[k])/h0*np.sqrt(len(hess))))
        for j, h in enumerate(hbasis[:5]):
            ev,eiv = np.linalg.eigh(h.reshape(d,d))
            for k in np.argsort(abs(ev))[-2:]:
                add(eiv[:,k],1.32*abs(ev[k])*s[j]/h0)
        # For sums of ridges, two Hessian slices share rank-one factors.
        # Generalized eigenvectors give candidates even when the factors are not orthogonal.
        rs = set(range(2,min(fullrank,5)+1))
        if 5 < fullrank <= min(d,len(grad)):
            rs.add(fullrank)
        for rank in sorted(rs):
            u = vs[:rank]
            mat = np.einsum('ai,hij,bj->hab',u,hess,u)
            mat /= np.maximum(1e-15,np.linalg.norm(mat,axis=(1,2)))[:,None,None]
            a,b,_ = np.linalg.svd(mat.reshape(len(mat),-1),full_matrices=False)
            mixed = np.einsum('hj,hab->jab',a[:,:min(4,len(a))],mat)
            for ii, jj in itertools.combinations(range(len(mixed)),2):
                h, hh = mixed[ii], mixed[jj]
                ev,v = eig(hh,h,check_finite=False)
                for k in range(rank):
                    if np.isfinite(ev[k]) and abs(ev[k].imag)<1e-8:
                        w=h@v[:,k].real
                        if np.linalg.norm(w)>.00025:
                            priority = (1.55 if rank==fullrank and fullrank<d else 1.18)
                            priority *= (.93**(ii+jj-1))*(ss[rank-1]/s0)**.10
                            add(u.T@w,priority)
    if not len(result):
        return np.empty((0,d)), vs, ss
    dirs = np.asarray(result)
    keep = []
    for j in np.argsort(priorities)[::-1]:
        if not keep or np.max(abs(dirs[keep]@dirs[j])) < .99925:
            keep.append(j)
            if len(keep) >= limit:
                break
    return dirs[keep],vs,ss
