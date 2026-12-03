"""Independent spectral checks, optionally interleaving executable variants.

The periodic stencil is diagonalized by the 2D DFT, and the paired
blocks have eigenvectors (1,1) and (1,-1).  These references do not
use the submission's polynomial, Krylov, or sparse direct solvers.
"""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import sys
import tempfile

import numpy as np
import scipy.sparse as sp
from scipy.fft import fft2, ifft2

sys.path.insert(0, "/workspace/task/tools")
from run_local import run_session


def phi(x):
    return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=(x != 0))


def torus(s, eta, requests, permuted, signed, rng, mixed=False):
    n = s*s
    g = np.arange(n).reshape(s,s)
    r = []
    w = (1., 2., 0.25, 0.5)
    shifts = ((1,0),(0,1),(1,1),(1,-1))
    for a,b in shifts:
        r.extend([np.roll(g, (a,b), axis=(0,1)).ravel(), np.roll(g, (-a,-b), axis=(0,1)).ravel()])
    t = eta / (4*sum(w))
    data_scale = 1.
    while t > 10000:
        data_scale *= 2
        t *= 0.5
    v = np.array([2*sum(w)] + [-a for a in w for _ in range(2)]) * data_scale
    mat = sp.csr_matrix((np.repeat(v, n), (np.tile(g.ravel(), 9), np.concatenate([g.ravel()] + r))), shape=(n,n))
    orth = None
    if mixed:
        h = np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]]) * 0.5
        orth = sp.kron(sp.eye(n//4), h, format="csr")
        mat = (orth @ mat @ orth.T).tocsr()
        mat.eliminate_zeros()
        t = eta / np.max(np.asarray(abs(mat).sum(axis=1)))
    q = (
        np.arange(s).reshape(s,1) / s,
        np.arange(s).reshape(1,s) / s,
    )
    eig = np.zeros((s,s))
    for (a,b),weight in zip(shifts,w):
        eig += (4*data_scale*weight*t) * np.sin(np.pi*(q[0]*a + q[1]*b))**2
    args = (requests,s,s)
    b0 = rng.uniform(-1,1,args)
    b1 = rng.uniform(-1,1,args)
    if requests > 1:
        b0[0] = 0
        b1[1] = 0
        b0[2] = 1.
        b1[2] = -1. / t if t > 1 else -1.
        b0[3] = 1.
        b1[3] = 0
        b0[4] = 0
        b1[4] = 1.
        b0[5] = 0
        b1[5] = 0
        b0[5,0,0] = 1.
    if mixed:
        if requests > 1:
            null = (orth @ np.full(n,0.5)).reshape(s,s)
            b0[2] = null
            b1[2] = (-1. / t if t > 1 else -1.) * null
            b0[3] = null
            b1[4] = null
        work0 = (orth.T @ b0.reshape(requests,n).T).T.reshape(args)
        work1 = (orth.T @ b1.reshape(requests,n).T).T.reshape(args)
    else:
        work0, work1 = b0,b1
    y = ifft2(np.exp(-eig)*fft2(work0) + (t*phi(eig))*fft2(work1)).real
    if mixed:
        y = (orth @ y.reshape(requests,n).T).T.reshape(args)
    if requests > 1:
        if mixed:
            y[2] = (1. + np.longdouble(t)*np.longdouble(b1[2,0,0])) * null
        else:
            y[2] = 1. + np.longdouble(t)*np.longdouble(b1[2,0,0])
    b0, b1, y = (z.reshape(requests,-1) for z in (b0,b1,y))
    if permuted:
        p = rng.permutation(n)
        mat = mat[p,:][:,p]
        b0,b1,y = (z[:,p] for z in (b0,b1,y))
    if signed:
        diag = rng.choice([1.,-1.],n)
        mat = (sp.diags(diag) @ mat @ sp.diags(diag)).tocsr()
        b0,b1,y = (z*diag for z in (b0,b1,y))
    mat.sort_indices()
    return mat,t,b0,b1,y


def paired(p, rng, cancellation=False):
    t = 8192.
    hi = np.exp2(rng.uniform(-16,3,p))
    lo = hi * np.exp2(rng.uniform(-47,-1,p))
    diag = (hi+lo)*0.5
    off = (hi-lo)*0.5*rng.choice([-1,1],p)
    ii = np.arange(2*p)
    vals = np.concatenate([np.repeat(diag,2),np.repeat(off,2)])
    a = sp.csr_matrix((vals,(np.tile(ii,2),np.concatenate([ii,ii^1]))),shape=(2*p,2*p))
    l0 = t*(diag+off)
    l1 = t*(diag-off)
    b0 = rng.uniform(-1,1,(16,2*p))
    b1 = rng.uniform(-1,1,(16,2*p))
    if cancellation:
        sign = np.sign(off)
        same = rng.uniform(-1,1,p)
        b0[:] = 0
        b1[:,::2] = same
        b1[:,1::2] = same*sign
    y = np.empty_like(b0)
    y0 = (np.exp(-l0)*((b0[:,::2]+b0[:,1::2])*0.5)
          + (t*phi(l0))*((b1[:,::2]+b1[:,1::2])*0.5))
    y1 = (np.exp(-l1)*((b0[:,::2]-b0[:,1::2])*0.5)
          + (t*phi(l1))*((b1[:,::2]-b1[:,1::2])*0.5))
    y[:,::2],y[:,1::2] = y0+y1,y0-y1
    a.sort_indices()
    return a,t,b0,b1,y


def four_blocks(p, rng):
    t = 8192.
    h = np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]])*0.5
    lam = np.array([2.**-14, 2.**-12, 1., 7.])
    block = (h * lam) @ h.T
    a = sp.kron(sp.eye(p),block,format="csr")
    b0 = rng.uniform(-1,1,(16,p,4))
    b1 = rng.uniform(-1,1,(16,p,4))
    s0 = np.array([0.37,0.45,0.,0.])
    b0[2] = h @ s0
    b1[2] = h @ (-np.exp(-t*lam)/(t*phi(t*lam))*s0)
    hh = h.astype(np.longdouble)
    l = np.longdouble(t)*lam.astype(np.longdouble)
    y = ((b0.astype(np.longdouble) @ hh)*np.exp(-l) +
         (b1.astype(np.longdouble) @ hh)*(t*phi(l))) @ hh.T
    return a,t,b0.reshape(16,4*p),b1.reshape(16,4*p),y.astype(float).reshape(16,4*p)


def cancel_modes(s, eta, rng):
    n = s*s
    g = np.arange(n).reshape(s,s)
    w = 2.**-14
    offsets = [np.roll(g,sign,axis=d).ravel() for d in (0,1) for sign in (-1,1)]
    values = np.repeat([2*(1+w),-w,-w,-1.,-1.],n)
    original = sp.csr_matrix((values,(np.tile(g.ravel(),5),np.concatenate([g.ravel()] + offsets))),shape=(n,n))
    h = np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]])*0.5
    u = sp.kron(sp.eye(n//4),h,format="csr") @ sp.diags(rng.choice([1.,-1.],n))
    a = (u @ original @ u.T).tocsr()
    a.eliminate_zeros()
    a.sort_indices()
    t = min(10000.,eta/np.max(np.asarray(abs(a).sum(axis=1))))
    b0 = rng.uniform(-1,1,(16,n))
    b1 = rng.uniform(-1,1,(16,n))
    idx = np.arange(s)
    modes = [np.resize([1.,0.,-1.,0.],s)[idx[:,None]] + np.zeros((1,s)),
             np.resize([1.,-1.],s)[idx[:,None]] + np.zeros((1,s))]
    f = np.exp(-t*np.array([2*w,4*w]))/(t*phi(t*np.array([2*w,4*w])))
    for j in range(4):
        c = 0.13 + 0.012*j
        d = 0.22 - 0.017*j
        b0[j] = u @ (c*modes[0]+d*modes[1]).ravel()
        b1[j] = u @ (-f[0]*c*modes[0]-f[1]*d*modes[1]).ravel()
    b0_original = (u.T @ b0.astype(np.longdouble).T).T.reshape(16,s,s)
    b1_original = (u.T @ b1.astype(np.longdouble).T).T.reshape(16,s,s)
    angle = np.arccos(np.longdouble(-1))*np.arange(s,dtype=np.longdouble)/s
    sin2 = np.sin(angle)**2
    eig = 4*np.longdouble(t)*(w*sin2[:,None]+sin2[None,:])
    y = ifft2(np.exp(-eig)*fft2(b0_original) + (t*phi(eig))*fft2(b1_original)).real
    y = (u @ y.reshape(16,n).T).T
    return a,t,b0,b1,y.astype(float)


def save_case(path, case, rtol):
    a, t, b0, b1, y = case
    np.savez(path, shape=a.shape, indptr=a.indptr, indices=a.indices, data=a.data,
             t=t, b0=b0, b1=b1, y_ref=y, rtol=rtol, atol=rtol*1e-3)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="*", default=["./run.sh"])
    p.add_argument("--side", type=int, default=160)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--requests", type=int, default=1, choices=(1,16))
    p.add_argument("--rtol", type=float, default=1e-10)
    p.add_argument("--eta", nargs="+", type=float, default=[0.01, 50, 5000, 95000])
    p.add_argument("--kinds", nargs="+", choices=("mesh","perm","signed","mixed","pair","cancel_pair","four_blocks","cancel_modes"),
                   default=["mesh","perm","signed","pair","cancel_pair"])
    args = p.parse_args()
    if args.side >= 340 or args.side < 4:
        p.error("--side must be in [4, 339]")
    if 9*args.side**2 > 1000000 and any(k in args.kinds for k in ("mesh","perm","signed")):
        p.error("CSR exceeds the protocol's nnz cap")
    if "mixed" in args.kinds and (args.side % 2 != 0 or 40*args.side**2 > 1000000):
        p.error("mixed stencil requires an even side and a smaller grid")
    if "cancel_modes" in args.kinds and (args.side % 4 != 0 or 24*args.side**2 > 1000000):
        p.error("two-mode stress test requires a side divisible by four and a smaller grid")
    allok = True
    with tempfile.TemporaryDirectory(prefix="exp-selftest-") as tm:
        for kind in args.kinds:
            for eta in args.eta if "pair" not in kind and kind != "four_blocks" else [0]:
                rng = np.random.default_rng(794)
                if "pair" in kind:
                    case = paired(args.side**2//2,rng,kind=="cancel_pair")
                elif kind == "four_blocks":
                    case = four_blocks(args.side**2//4,rng)
                elif kind == "cancel_modes":
                    case = cancel_modes(args.side,eta,rng)
                else:
                    case = torus(args.side,eta,args.requests,kind=="perm",kind=="signed",rng,kind=="mixed")
                case_path = Path(tm)/"case.npz"
                save_case(case_path, case, args.rtol)
                measures = [[] for cmd in args.command]
                for rep in range(args.repeats):
                    for cmd, times in zip(args.command, measures):
                        r = run_session(cmd, case_path, repeat=rep+1)
                        times.append(r)
                for cmd, rs in zip(args.command, measures):
                    score = max((e["scaled_error"] or 0)
                                for r in rs for e in r["errors"]) if any(r["errors"] for r in rs) else float("inf")
                    ok = all(r["valid"] for r in rs)
                    allok &= ok
                    errors = rs[-1]['errors']
                    worst = int(np.argmax([(e["scaled_error"] or 0) for e in errors])) if errors else -1
                    print(f"{kind:12} {eta:8g} {cmd:24} {median((r['time_seconds'] or 0)*1e3 for r in rs):10.3f} ms"
                          f"  tol_used={score:.3g}  worst_req={worst}  {rs[-1]['reason']}", flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
