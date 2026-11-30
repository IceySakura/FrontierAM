import math

import numpy as np
from scipy import linalg

from problem import norm


def smat(v, d):
    out = np.zeros((d, d))
    i = 0
    for j in range(d):
        out[:j, j] = v[i:i + j] / math.sqrt(2.0)
        out[j, :j] = out[:j, j]
        out[j, j] = v[i + j]
        i += j + 1
    return out


def svec(M):
    d = len(M)
    out = np.empty(d * (d + 1) // 2)
    i = 0
    for j in range(d):
        out[i:i + j] = math.sqrt(2.0) * M[:j, j]
        out[i + j] = M[j, j]
        i += j + 1
    return out


def exp_defect(a, b, c):
    boundary = max(abs(b), a, -c, 0.0)
    if b > 0 and c > 0:
        return min(boundary, max(0.0, a - b * (math.log(c) - math.log(b))))
    return boundary


def cone_defect(v, cones, dual=False):
    worst = 0.0
    start = 0
    for block in cones:
        kind, d = block["type"], block["dim"]
        width = d * (d + 1) // 2 if kind == "psd" else d
        u = v[start:start + width]
        start += width
        u = u / max(1.0, norm(u))
        if kind == "zero":
            r = 0.0 if dual else norm(u)
        elif kind == "nonnegative":
            r = max(0.0, -float(np.min(u)))
        elif kind == "soc":
            r = max(0.0, np.linalg.norm(u[1:]) - u[0])
        elif kind == "exponential":
            r = exp_defect(-u[1], -u[0], math.e * u[2]) if dual else exp_defect(*u)
        else:
            eig = linalg.eigh(smat(u, d), subset_by_index=[0, 0], eigvals_only=True,
                             check_finite=False)
            r = max(0.0, -eig[0])
        worst = max(worst, r)
    return worst


def check(problem, result, tol=9.5e-9):
    status = result.get("status")
    if status == "unresolved":
        return False
    try:
        if not all(np.isfinite(result[k]).all() for k in ("x", "s", "z") if k in result):
            return False
        P, A, q, b, cones = problem.P, problem.A, problem.q, problem.b, problem.cones
        if status == "solved":
            x, s, z = result["x"], result["s"], result["z"]
            Ax, Px, Atz = A @ x, P @ x, A.T @ z
            if not all(np.isfinite(v).all() for v in (Ax, Px, Atz)):
                return False
            rp = norm(Ax + s - b) / (1 + max(norm(Ax), norm(s), norm(b)))
            rd = norm(Px + q + Atz) / (1 + max(norm(Px), norm(q), norm(Atz)))
            p = .5 * (x @ Px) + q @ x
            d = -.5 * (x @ Px) - b @ z
            gap = abs(p - d)
            if not np.isfinite([rp, rd, p, d, gap]).all():
                return False
            if max(rp, rd) > tol or gap > tol * max(1.0, abs(p), abs(d)):
                return False
            return max(cone_defect(s, cones), cone_defect(z, cones, True)) <= tol
        aa = norm(A.data) or 1.0
        if status == "primal_infeasible":
            z = result["z"] / norm(result["z"])
            beta = -(b / norm(b)) @ z
            return (beta > 1e-8 and norm(A.T @ z / aa) <= tol * beta
                    and cone_defect(z, cones, True) <= tol * beta)
        if status == "dual_infeasible":
            xn = norm(result["x"])
            x, s = result["x"] / xn, result["s"] / xn
            alpha = -(q / norm(q)) @ x
            pp = norm(P.data) or 1.0
            return (alpha > 1e-8 and norm(P @ x / pp) <= tol * alpha
                    and norm((A @ x + s) / aa) <= tol * alpha
                    and cone_defect(s / aa, cones) <= tol * alpha)
    except (ValueError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError):
        pass
    return False
