"""Symmetric shift-invert Lanczos for y = exp(-tL) b0 + t*phi1(-tL) b1.

Key identity (theta > t*lam_max(L), so B = (theta I + tL)^{-1} is SPD):

    mu_j  = eigenvalue of B  in  [1/(theta + t lam_max), 1/theta]
    x_j   = 1/mu_j - theta   = t * lam_j  >= 0
    exp(-tL) b       ->  sum_j exp(-x_j) <q_j, b> q_j
    t phi1(-tL) b    ->  sum_j t(1 - e^{-x_j})/x_j <q_j, b> q_j

Both functions are evaluated on the same small tridiagonal T, so one Lanczos
run per right-hand side yields both terms.  Because B's spectrum is a smooth
bijective remap of [0, t lam_max], Krylov convergence is governed by the
condition 1 + t lam_max/theta ~ 2 rather than by beta = t lam_max itself.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def shift_invert_factor(L, t, theta):
    n = L.shape[0]
    P = (t * L + theta * sp.eye(n, format='csr')).tocsc()
    return sla.splu(P)


def si_lanczos(lu, b, m_max, theta, t, tol_rel=1e-14):
    """Return (y_exp, y_phi) = (exp(-tL)b, t phi1(-tL) b) via shift-invert Lanczos."""
    n = b.shape[0]
    nrm = float(np.linalg.norm(b))
    if nrm == 0.0:
        return np.zeros(n), np.zeros(n)
    V = np.empty((n, m_max + 1))
    a = np.zeros(m_max); be = np.zeros(m_max)
    V[:, 0] = b / nrm
    beta = 0.0
    k = m_max
    for j in range(m_max):
        w = lu.solve(V[:, j])
        if j > 0:
            w -= beta * V[:, j - 1]
        al = float(V[:, j] @ w)
        a[j] = al
        w -= al * V[:, j]
        w -= V[:, :j + 1] @ (V[:, :j + 1].T @ w)
        beta = float(np.linalg.norm(w))
        be[j] = beta
        if beta <= tol_rel * nrm:
            k = j + 1
            break
        V[:, j + 1] = w / beta
    kk = k
    T = np.diag(a[:kk])
    if kk > 1:
        T += np.diag(be[:kk - 1], 1) + np.diag(be[:kk - 1], -1)
    ev, Q = np.linalg.eigh(T)
    x = 1.0 / ev - theta          # = t * lambda, >= 0
    e = np.exp(-x)
    ratio = np.ones_like(x)
    nz = x > 1e-300
    ratio[nz] = (1.0 - e[nz]) / x[nz]
    c = Q[0, :]
    y_exp = nrm * (V[:, :kk] @ (Q @ (e * c)))
    y_phi = nrm * (t * (V[:, :kk] @ (Q @ (ratio * c))))
    return y_exp, y_phi
