"""Univariate features learned from the exploratory line traces."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre


class Profiles:
    def __init__(self, t, lines):
        self.d,self.m,_ = lines.shape
        self.curves = []
        self.strength = []
        q,w = roots_legendre(26)
        q,w = (q+1)*.5,w*.5
        energy = []
        for j in range(self.d):
            z = lines[j]
            fit = CubicSpline(t,z.T,axis=0)
            center = fit.integrate(0,1)
            val = fit(q)-center
            g = val.T@(w[:,None]*val)
            eig, Q = np.linalg.eigh(g)
            top = max(1e-24,eig[-1])
            floor = np.maximum(eig,0)+.025*top
            use = eig > .0004*top
            # Retain variation in the stronger traces rather than fully
            # whitening patterns that are weakly supported.
            v = Q*(use/np.power(floor,.26))
            norm = np.sqrt(np.sum(np.maximum(eig,0)*use/np.power(floor,.52)))
            self.curves.append((fit,center,v/max(norm,1e-12)))
            energy.append(np.sqrt(np.sum(np.maximum(eig,0))/self.m))
        self.strength = np.clip(np.array(energy)/max(1e-15,max(energy)),0,1)**.52
        self.strength[self.strength<.045] = 0.

    def features(self,x):
        return np.array([(f(x[:,j])-c)@v for j,(f,c,v) in enumerate(self.curves)])

    def gram(self, xa, xb=None):
        a = self.features(xa)
        b = a if xb is None else self.features(xb)
        return .55 + (a@b.transpose(0,2,1))


def from_scout(x,y,d):
    if len(x) == 0 or len(x)%(11*d):
        return None
    return Profiles(np.linspace(0,1,11),y.reshape(d,-1,11))
