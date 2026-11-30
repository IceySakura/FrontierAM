"""Fit an exercise payoff with a Gaussian-integrable exponential control."""
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import ndtr

from hinge import feature_derivatives, hinge_features


def quadratic_prob(c, a, b, linear=None, constant=1., quadratic=None):
    """Expectation of a quadratic weight on a quadratic Gaussian event."""
    g = c + a.sum()
    sd = np.sqrt(2*(a @ a)+(b @ b))
    trace = 0. if quadratic is None else np.trace(quadratic)
    mean_weight = constant+trace
    if sd < 1e-12*max(1.,abs(g)):
        return mean_weight*float(g > 0.)
    if np.linalg.norm(a) <= 1e-9*sd:
        v = mean_weight*ndtr(g/sd)
        pdf = np.exp(-.5*(g/sd)**2)/np.sqrt(2*np.pi)
        if linear is not None:
            v += (linear @ b)/sd*pdf
        if quadratic is not None:
            v -= (g/sd)*pdf*((b @ quadratic @ b)/(sd*sd))
        return float(v)
    if abs(g) > 140.*sd:
        return mean_weight*float(g > 0.)
    sc = max(abs(g)*.2,sd)
    c,a,b = c/sc,a/sc,b/sc
    b2 = b*b
    def log_cf(t):
        w = -2j*t*a
        return 1j*t*c - .5*np.log1p(w).sum() - .5*t*t*np.sum(b2/(1.+w))
    def fun(t):
        amp = constant
        if linear is not None or quadratic is not None:
            v = 1./(1.-2j*t*a)
            w = 1j*t*b*v
            if linear is not None:
                amp += linear @ w
            if quadratic is not None:
                amp += w @ quadratic @ w+np.diag(quadratic) @ v
        return float((amp*np.exp(log_cf(t))).imag/t)
    upper = 32.
    while upper < 32768. and log_cf(upper).real > -21:
        upper *= 2
    if log_cf(upper).real > -15.6:
        return None
    value = 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",IntegrationWarning)
        l,r = 0.,2.
        while l < upper:
            value += quad(fun,l,r,epsabs=8e-10,epsrel=6e-8,limit=190)[0]
            l,r = r,min(upper,4*r)
    value = .5*mean_weight+value/np.pi
    return float(np.clip(value,0.,1.)) if linear is None and quadratic is None and constant==1. else float(value)


def _range(beta,d,k):
    a = np.diag(beta[1+d:1+2*d]/np.sqrt(2.))
    i,j = np.triu_indices(k,1)
    a[i,j] = a[j,i] = beta[1+2*d:]*.5
    w,U = np.linalg.eigh(a)
    return beta[0]-np.trace(a),w,beta[1:d+1] @ U


def log_call_mean(beta,d,k,scale):
    c,a,b = _range(beta,d,k)
    den = 1.-2.*a
    if den.min() < .25:
        return None
    p = quadratic_prob(c,a,b)
    if p is None:
        return None
    shift = b/den
    log_z = c-.5*np.log(den).sum()+.5*(b @ shift)
    cp = c + ((a*shift+b) @ shift)
    p2 = quadratic_prob(cp,a/den,(b+2*a*shift)/np.sqrt(den))
    if p2 is None:
        return None
    return scale*max(0., np.exp(log_z)*p2-p)


def choose_payoff(t, y, nt, best, grads):
    p = y[:nt]>0.
    if np.count_nonzero(p) < 90 or np.count_nonzero(~p) < 8:
        return None
    d = t.shape[1]
    yscale = np.median(y[:nt][p])
    ng = len(grads) if grads is not None else 0
    wins = None
    for k in (min(4,d),min(8,d)):
        X = hinge_features(t,k)
        reg = np.ones(X.shape[1])*5.
        reg[:1+d] = 1.3
        reg[0] = .035
        if ng:
            keep = y[:ng]>0.
            G = feature_derivatives(t[:ng][keep],k)
            GG = G.reshape(-1,X.shape[1])
            GTG = GG.T @ GG
        for K in yscale*np.array([.6,1.15,2.2,4.2,8.0,16.]):
            target = np.log1p(y[:nt]/K)
            w = (1.+ y[:nt]/max(K,1e-100)).clip(1.,4.)
            M = X[:nt][p]
            M0 = M.T @ (w[p,None]*M)
            M0.flat[::len(M0)+1] += reg
            q0 = M.T @ (w[p]*target[p])
            if ng:
                g = (grads[keep]/(K+y[:ng][keep,None])).ravel()
                M0 += 3.5*GTG
                q0 += 3.5*(GG.T @ g)
            beta = np.linalg.solve(M0,q0)
            zeros = (~p)&(X[:nt] @ beta > .008)
            if np.any(zeros):
                Z = X[:nt][zeros]
                beta = np.linalg.solve(M0+.4*(Z.T @ Z),q0)
            pred = K*np.expm1(np.maximum(0.,(X[nt:] @ beta).clip(-2.,18.)))
            e = np.mean((pred-y[nt:])**2)
            if e < best*.90:
                wins = k, K, beta
                best = e
    if wins is None:
        return None
    k,K,beta = wins
    mu = log_call_mean(beta,d,k,K)
    if mu is None or not np.isfinite(mu) or abs(mu-np.mean(y)) > max(3.,5*np.std(y)):
        return None
    return float(mu),lambda z: K*np.expm1(np.maximum(0.,(hinge_features(z,k) @ beta).clip(-2.,700.)))
