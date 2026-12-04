"""Estimate variable heights of already localized coordinate jumps."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.stats import qmc

from edges import Jump, contribution
from kernel import polynomial_constraints


@dataclass
class AxisJump(Jump):
    coef: np.ndarray | None = None
    degree: int = 2

    def __call__(self,x):
        j = np.flatnonzero(self.normal)[0]
        m = x@self.normal > self.offset
        est = np.zeros(len(x))
        if np.any(m):
            u = np.delete(x[m],j,axis=1)
            est[m] = polynomial_constraints(u,self.degree)@self.coef
        return est

    def integral(self):
        j = np.flatnonzero(self.normal)[0]
        a = self.offset/self.normal[j]
        volume = 1-a if self.normal[j]>0 else a
        return float(volume*self.coef[0])


def train(f,y,reg):
    k = f.T@f
    k.flat[::len(k)+1] += reg*len(f)
    k[0,0] -= reg*len(f)
    l = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
    return cho_solve((l,True),f.T@y,check_finite=False)


def improve(oracle, models, d, seed):
    result = list(models)
    for i,m in enumerate(models):
        if not isinstance(m,Jump) or not m.varying or np.count_nonzero(m.normal)!=1:
            continue
        if oracle.left < 1128:
            break
        j = np.flatnonzero(m.normal)[0]
        cut = m.offset/m.normal[j]
        width = min(4e-6,.2*cut,.2*(1-cut))
        if width <= 9e-8:
            continue
        z = qmc.Sobol(d-1,scramble=True,seed=(seed+1507339*(i+1))).random_base2(6)
        p = np.insert(z,j,cut,axis=1)
        q = np.r_[p-width*m.normal,p+width*m.normal]
        y = oracle(q)-contribution([v for k,v in enumerate(models) if k!=i],q)
        y = y[64:]-y[:64]
        sd = np.std(y)
        if sd <= 1e-14:
            continue
        val = np.mean((y[48:] - np.mean(y[:48]))**2)**.5
        best = None
        for degree in (1,2,3):
            f = polynomial_constraints(z,degree)
            for reg in (.000001,.001,.019,.075,.27):
                c = train(f[:48],y[:48],reg)
                er = np.mean((f[48:]@c-y[48:])**2)**.5
                if best is None or er<best[0]:
                    best = er,degree,reg,f
        er,degree,reg,f = best
        if er < .59*val:
            c = train(f,y,reg)
            result[i] = AxisJump(m.normal,m.offset,m.height,True,c,degree)
    return result
