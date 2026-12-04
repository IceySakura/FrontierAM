"""Gaussian rules for sums of independent uniforms."""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre


def gaussian_of_discrete(t, p, n):
    """Gaussian n-point rule of a positive discrete probability measure."""
    v = np.zeros((len(t),n))
    v[:,0] = np.sqrt(p/p.sum())
    alpha = np.empty(n)
    beta = np.empty(n-1)
    for j in range(n):
        a = t*v[:,j]
        alpha[j] = a@v[:,j]
        if j+1==n:
            break
        q = a - v[:,:j+1]@(v[:,:j+1].T@a)
        q -= v[:,:j+1]@(v[:,:j+1].T@q)
        beta[j] = np.linalg.norm(q)
        if beta[j] < 1e-15:
            # Degenerate moments are already represented by the smaller rule.
            alpha, beta = alpha[:j+1], beta[:j]
            break
        v[:,j+1] = q/beta[j]
    t, u = eigh_tridiagonal(alpha,beta,check_finite=False)
    return t,u[0]**2


def projected_gauss(w,n):
    t,p = roots_legendre(n)
    t,p = t*.5,p*.5
    last = None
    for h in sorted(abs(w[w!=0]),reverse=True):
        if last is None:
            last = t*h,p
        else:
            a,b = last
            last = gaussian_of_discrete((a[:,None]+h*t).ravel(), (b[:,None]*p).ravel(),n)
    a,b = last
    return a+.5,b
