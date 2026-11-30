import math

import numpy as np
from scipy import linalg

from problem import norm
from verify import check


def nonlinear(p, initial, max_iter=4):
    if p.n > 1500 or any(c["type"] == "psd" for c in p.cones):
        return None
    x, oldz = initial["x"].copy(), initial["z"].copy()
    Ax = p.A @ x
    s = p.b - Ax
    terms = []
    multipliers = []
    start = 0
    zbase = np.zeros(p.m)
    for cone in p.cones:
        kind, d = cone["type"], cone["dim"]
        sl = slice(start, start + d)
        if kind == "zero":
            rows = np.arange(start, start + d)
            terms.append(("equality", rows, p.A[rows, :].toarray(), p.b[rows], len(multipliers)))
            multipliers.extend(oldz[rows])
        elif kind == "nonnegative":
            rows = np.arange(start, start + d)
            active = np.abs(s[sl]) < 1e-5 * (1 + np.abs(p.b[sl]) + np.abs(Ax[sl]))
            rows = rows[active]
            if len(rows):
                terms.append(("linear", rows, p.A[rows, :].toarray(), p.b[rows], len(multipliers)))
                multipliers.extend(oldz[rows])
        elif kind == "soc":
            t, v = s[start], s[start + 1:start + d]
            r = np.linalg.norm(v)
            if t - r < 1e-5 * max(1.0, abs(t), r):
                A = p.A[sl, :].toarray()
                if max(abs(t), r) < 1e-7:
                    rows = np.arange(start, start + d)
                    terms.append(("linear", rows, A, p.b[sl], len(multipliers)))
                    multipliers.extend(oldz[sl])
                else:
                    terms.append(("soc", sl, A, p.b[sl], len(multipliers)))
                    multipliers.append(oldz[start])
        elif kind == "exponential":
            a, b, c = s[sl]
            if b <= 1e-9 or c <= 1e-9:
                return None
            g = a - b * (math.log(c) - math.log(b))
            if g > -1e-5 * max(1, abs(a), abs(b), abs(c)):
                terms.append(("exponential", sl, p.A[sl, :].toarray(), p.b[sl], len(multipliers)))
                multipliers.append(-oldz[start])
        start += d
    if not multipliers or len(multipliers) > 12000:
        return None
    lam = np.asarray(multipliers)
    eqterms = [term for term in terms if term[0] == "equality"]
    if eqterms:
        B0 = np.vstack([term[2] for term in eqterms])
        b0 = np.concatenate([term[3] for term in eqterms])
        eqrows = np.concatenate([term[1] for term in eqterms])
        eqoffs = np.concatenate([np.arange(term[4], term[4] + len(term[1])) for term in eqterms])
        eqscale = np.maximum(np.max(np.abs(B0), axis=1), 1e-12)
        B0n = B0 / eqscale[:, None]
        Q0, R0, piv0 = linalg.qr(B0n.T, mode="full", pivoting=True, check_finite=False)
        diag0 = np.abs(np.diag(R0))
        rank0 = int(np.sum(diag0 > max(1, diag0.max(initial=0.0)) * 1e-12))
        sel0 = piv0[:rank0]
        Qe, N = Q0[:, :rank0], Q0[:, rank0:]
        Re = R0[:rank0, :rank0]
        dx0 = linalg.solve_triangular(Re.T, (b0 / eqscale - B0n @ x)[sel0],
                                     lower=True, check_finite=False)
        x += Qe @ dx0
        independent = np.ones(len(lam), dtype=bool)
        independent[eqoffs] = False
        otheroffs = np.flatnonzero(independent)
    else:
        N = np.eye(p.n)
        otheroffs = np.arange(len(lam))
    nr = N.shape[1]
    for iteration in range(max_iter):
        H = p.P.toarray()
        jac, values = [], []
        z = zbase.copy()
        for kind, rows, A, b, off in terms:
            if kind in ("linear", "equality"):
                jac.append(A)
                values.append(A @ x - b)
                z[rows] = lam[off:off + len(rows)]
            elif kind == "soc":
                ss = b - A @ x
                r = np.linalg.norm(ss[1:])
                if r < 1e-12:
                    return None
                u = ss[1:] / r
                av = u @ A[1:, :]
                jac.append((A[0, :] - av)[None, :])
                values.append(np.array([r - ss[0]]))
                H += (lam[off] / r) * (A[1:, :].T @ A[1:, :] - np.outer(av, av))
                z[rows] = lam[off] * np.r_[1.0, -u]
            else:
                ss = b - A @ x
                a, v, w = ss
                if v <= 0 or w <= 0:
                    return None
                L = math.log(w) - math.log(v)
                grad = np.array([1.0, 1.0 - L, -v / w])
                jac.append((-grad @ A)[None, :])
                values.append(np.array([a - v * L]))
                hs = np.array([[0, 0, 0], [0, 1 / v, -1 / w], [0, -1 / w, v / (w * w)]])
                H += lam[off] * (A.T @ hs @ A)
                z[rows] = -lam[off] * grad
        rd = p.P @ x + p.q + p.A.T @ z
        if eqterms:
            dl = linalg.solve_triangular(Re, -Qe.T @ rd, check_finite=False)
            dl /= eqscale[sel0]
            lam[eqoffs[sel0]] += dl
            z[eqrows[sel0]] += dl
            rd = p.P @ x + p.q + p.A.T @ z
        trial = {"status": "solved", "x": x, "s": p.b - p.A @ x, "z": z}
        if check(p, trial):
            return trial
        if nr == 0 or not len(otheroffs):
            return None
        B = np.vstack(jac)
        g = np.concatenate(values)
        B = B[otheroffs, :] @ N
        g = g[otheroffs]
        scales = np.maximum(np.max(np.abs(B), axis=1), 1e-12)
        Bn = B / scales[:, None]
        _, R, piv = linalg.qr(Bn.T, mode="economic", pivoting=True, check_finite=False)
        diag = np.abs(np.diag(R))
        rank = int(np.sum(diag > max(diag.max(initial=0.0), 1.0) * 1e-11))
        selected = piv[:rank]
        Bt = Bn[selected, :]
        Hn = N.T @ H @ N
        K = np.block([[Hn, Bt.T], [Bt, np.zeros((rank, rank))]])
        rhs = np.r_[-N.T @ rd, -g[selected] / scales[selected]]
        reg = 1e-12 * max(1, norm(np.diag(H)))
        kr = K + np.diag(np.r_[np.full(nr, reg), np.full(rank, -reg)])
        try:
            lu = linalg.lu_factor(kr, check_finite=False)
            delta = linalg.lu_solve(lu, rhs, check_finite=False)
            for _ in range(3):
                delta += linalg.lu_solve(lu, rhs - K @ delta, check_finite=False)
        except (ValueError, np.linalg.LinAlgError):
            return None
        if not np.isfinite(delta).all():
            return None
        x += N @ delta[:nr]
        lam[otheroffs[selected]] += delta[nr:] / scales[selected]
    return None
