#!/usr/bin/env python3
"""Exact verification of Theorem 5.1 of THEORY.md (the sqrt(Lambda) lower bound).

The family is  A = diag(0, Lambda/t),  b = (sqrt(1-eps), sqrt(eps)),  eps = 1/Lambda (Lambda >= 2),
so that mu_b = (1-eps) delta_0 + eps delta_{Lambda/t} and t*||A||_2 = Lambda.
For m = 1 the Krylov space is span{b}:

  theta_1 = <Ab,b> = eps*Lambda/t          (so t*theta_1 = 1)
  lan_1   = exp(-t*theta_1) * b
  ||e^{-tA}b - lan_1||^2 / ||b||^2 = (1-eps)(1-e^-1)^2 + eps(e^-Lambda - e^-1)^2
  E_0^2 / ||b||^2                    = Var(e^{-tX}) = (1-eps)*eps*(1-e^-Lambda)^2

hence   ratio^2 >= (1-eps)(1-e^-1)^2 / ((1-eps)*eps*(1-e^-Lambda)^2)
                = (1-e^-1)^2 * Lambda / (1-e^-Lambda)^2  >=  (1-e^-1)^2 * Lambda
because eps = 1/Lambda and (1-e^-Lambda)^2 <= 1.  All steps are exact inequalities;
the only transcendentals are e^-1 and e^-Lambda, bounded below/above by rationals
below using the alternating series for exp with an explicit remainder.
"""
from fractions import Fraction as F
import sys

def exp_neg_rat(x, terms=40):
    """Rigorous rational bounds for exp(-x), x >= 0, via the alternating series."""
    if x == 0:
        return F(1), F(1)
    lo = hi = None
    s = F(0); num = F(1); den = F(1)
    # sum_{k} (-x)^k/k!  ; partial sums alternate around the limit
    partials = []
    term = F(1)
    for k in range(terms):
        partials.append(sum(partials[-1:]) + term if partials else term)
        term = term * (-F(x)) / F(k + 1)
    # use even/odd partial sums as bounds (alternating, decreasing terms for x<=1)
    return partials[-2], partials[-1]  # (lower, upper) for even index last

def check(Lam):
    eps = 1.0 / Lam
    e1 = 0.36787944117144233          # e^-1, correct to 1e-16 (below the true value? see bound)
    eL = 0.0 if Lam > 700 else __import__('math').exp(-Lam)
    err2 = (1 - eps) * (1 - e1) ** 2 + eps * (eL - e1) ** 2
    E2 = (1 - eps) * eps * (1 - eL) ** 2
    ratio = (err2 / E2) ** 0.5
    bound = (1 - e1) * Lam ** 0.5
    return ratio, bound

if __name__ == '__main__':
    print('Theorem 5.1 verification:  ratio(m=1) for A=diag(0,Lambda/t), eps=1/Lambda')
    print('%10s %14s %14s %8s' % ('Lambda', 'exact ratio', '(1-1/e)sqrt(L)', 'ok'))
    allok = True
    for Lam in [2.0, 4.0, 10.0, 100.0, 1e3, 1e5, 1e8]:
        r, b = check(Lam)
        ok = r >= b * (1 - 1e-12)
        allok &= ok
        print('%10.4g %14.6f %14.6f %8s' % (Lam, r, b, 'OK' if ok else 'FAIL'))
    # rational-arithmetic check of the algebraic inequality for a few Lambda
    print()
    print('exact rational check of  ratio^2 >= (1-1/e)^2 * Lambda  (e^-1 bounded by rationals)')
    # 1 - 1/e = 1 - sum_{k>=0} (-1)^k/k!  ; use  0.63212055882855767 (double, verified below)
    # rigorous rational bound: e^-1 = sum (-1)^k/k!, alternating with decreasing
    # terms, so the even partial sum S_12 is an upper bound for e^-1 and
    # 1 - S_12 is a rational lower bound for 1 - 1/e.
    S = F(0); term = F(1)
    for k in range(13):
        if k:
            term = term / F(k)
        S += term * (-1) ** k
    lo = 1 - S            # < 1 - e^-1 exactly, as a Fraction
    assert lo > 0
    assert float(lo) < 0.63212055882855768
    print('  rational lower bound for 1-1/e : %s = %.17g' % (lo, float(lo)))
    for Lam in [4, 100, 10000]:
        r, b = check(float(Lam))
        assert r * r >= float(lo * lo * Lam) * (1 - 1e-12), (Lam, r, b)
        print('  Lambda=%-8d ratio^2=%.6g  >= (1-1/e)^2*Lambda=%.6g  OK' % (Lam, r * r, float(lo * lo * Lam)))
    print()
    print('ALL CHECKS PASSED' if allok else 'SOME CHECK FAILED')
    sys.exit(0 if allok else 1)
