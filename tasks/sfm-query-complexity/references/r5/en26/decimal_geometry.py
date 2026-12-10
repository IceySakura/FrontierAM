"""Slow range-audit backend for EN26: same formulas using stdlib Decimal.

Not a selection axis. This allows running the full equations from the origin
without forcing the thin threshold or its square into a binary64 exponent.
The benchmarked protocol backend is binary64. Neither backend is exact reals.
"""
from decimal import Decimal as D, getcontext
import math

import numpy as np


def zeros(shape):
    return np.full(shape,D(0),dtype=object)


def eye(n):
    return np.diag([D(1)]*n) + zeros((n,n))


def solve(A, rhs):
    """Pivoted dense elimination; NumPy LAPACK would cast away Decimal range."""
    n = len(A)
    B = np.asarray(rhs,dtype=object).reshape(n,-1)
    U = np.concatenate((A,B),axis=1)
    for i in range(n):
        j = i + np.argmax(np.abs(U[i:,i]))
        if not U[j,i]:
            raise ArithmeticError("singular Decimal linear system")
        if i != j:
            U[[i,j]] = U[[j,i]]
        U[i,i:] /= U[i,i]
        if i+1 < n:
            U[i+1:,i:] -= U[i+1:,i,None]*U[i,i:]
    X = U[:,n:].copy()
    for i in range(n-1,-1,-1):
        if i+1 < n:
            X[i] -= U[i,i+1:n] @ X[i+1:]
    return X.reshape(rhs.shape)


class DecimalBarrier:
    def __init__(self,n):
        # Enough exponent and working digits to distinguish O(delta²) squared
        # widths from order-one entries, with guard digits. Still finite precision.
        digits = math.ceil(20*(100*math.log10(2) + math.log10(n+1)))
        getcontext().prec = 4*digits+64
        self.n = n
        self.lam,self.gamma,self.tau = D(2)**-10,D(2)**-28,D(2)**-28
        self.delta = (D(2)**100*(n+1))**-20
        self.V,self.rho = zeros((0,n)),zeros(0)
        self.J,self.x = eye(n),zeros(n)
        self.Hinv = self.J/2
        self.newton_steps = 0

    def lift(self,x):
        return self.J@x

    def data(self,x):
        V = np.vstack([eye(self.n),-eye(self.n),self.V])
        s = np.r_[np.full(2*self.n,D(1)),self.rho]-V@self.lift(x)
        if min(s)<=0:
            raise ArithmeticError("nonpositive decimal slack")
        A = V/s[:,None]
        H = A.T@A
        Hi = solve(H,eye(self.n))
        Pi = (A@Hi)@A.T
        Z = A@self.J
        ell = Pi.diagonal()
        g = Z.T@(ell+self.lam)
        T = Z.T@(np.diag(3*ell+self.lam)-2*(Pi*Pi))@Z
        return s,Hi,Z,ell,Z.T@Z,g,T

    def center(self,check,penalty=None):
        while True:
            check()
            s,Hi,Z,ell,K,g,T = self.data(self.x)
            tol=self.tau
            if penalty is not None:
                w,P = penalty
                K=K+w/self.lam*P
                g=g+w*(P@self.x)
                T=T+w*P
                tol/=8
            residual2=g@solve(K,g)
            if residual2<0:
                raise ArithmeticError("negative decimal center residual")
            if residual2<=tol**2:
                self.Hinv=Hi
                return Z
            self.x=self.x-solve(T,g)
            self.newton_steps+=1

    def wide(self,b,check):
        d=b@self.Hinv@b
        if d<=0:
            raise ArithmeticError("nonpositive decimal inverse width")
        v=(d/self.gamma).sqrt()
        if v<self.delta:
            return False
        self.V=np.vstack((self.V,b))
        self.rho=np.append(self.rho,v+b@self.lift(self.x))
        self.center(check)
        return True

    def certificate_weights(self, norm_creation,current_sigma):
        s,_,Z,ell,H,g,_=self.data(self.x)
        phi=((ell+self.lam-Z@solve(H,g))/s)[2*self.n:]
        a=np.array([v/cr if sig else D(0) for v,cr,sig in zip(phi,norm_creation,current_sigma)])
        if min(a)<0 or not sum(a):
            raise ArithmeticError("unresolved decimal certificate")
        return a/sum(a)

    def contract(self,Jnew,check):
        T=self.J.T@Jnew
        P=eye(len(self.x))-T@T.T
        theta0=1/(64*(400/self.lam).sqrt())
        weight=self.tau/(8*self.n)
        while True:
            Z=self.center(check,(weight,P))
            u=-(P@self.x)
            displacement=Z@u
            if displacement@displacement<=(self.tau/(32*(3+self.lam)))**2:
                self.x=T.T@(self.x+u)
                self.J=Jnew
                _,self.Hinv,_,_,H,g,_=self.data(self.x)
                if g@solve(H,g)>self.tau**2:
                    raise ArithmeticError("uncertified decimal contraction")
                return
            mu=weight.sqrt()*(u@u).sqrt()
            weight*=1+theta0/max(1,mu)
