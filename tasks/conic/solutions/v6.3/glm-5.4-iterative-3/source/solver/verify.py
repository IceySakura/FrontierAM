"""Independent verification of a candidate solution (mirrors the grader)."""
import numpy as np

TOL = 1e-8


def _norm(v):
    return float(np.max(np.abs(v))) if v is not None and np.size(v) else 0.0


def cone_defect(blocks, v, dual):
    worst = 0.0
    for blk in blocks:
        u = v[blk.start:blk.start + blk.width]
        if u.size == 0:
            continue
        nu = _norm(u)
        if nu > 0:
            u = u / max(1.0, nu)
        if blk.kind == "zero":
            d = 0.0 if dual else _norm(u)
        elif blk.kind == "nonnegative":
            d = max(0.0, -float(np.min(u)))
        elif blk.kind == "soc":
            d = max(0.0, float(np.sqrt(u[1:] @ u[1:])) - float(u[0]))
        elif blk.kind == "exponential":
            t = np.array([-u[1], -u[0], np.e * u[2]]) if dual else u
            a, b, c = float(t[0]), float(t[1]), float(t[2])
            B = max(abs(b), max(a, 0.0), max(-c, 0.0))
            if b > 0.0 and c > 0.0:
                d = min(B, max(0.0, a - b * (np.log(c) - np.log(b))))
            else:
                d = B
        else:
            S = blk.smat(u)
            d = max(0.0, -float(np.linalg.eigvalsh(S)[0]))
        worst = max(worst, d)
    return worst


def check(p, status, x, s, z, tol=TOL):
    """Return True if (status, x, s, z) satisfies the grader's conditions."""
    try:
        if status == "unresolved":
            return False
        if status == "solved":
            if x is None or s is None or z is None:
                return False
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(s)) and np.all(np.isfinite(z))):
                return False
            Ax = p.Amat.matvec(x)
            Atz = p.Amat.rmatvec(z)
            Px = p.Pmat.matvec(x) if p.Pmat is not None else np.zeros(p.n)
            rp = _norm(Ax + s - p.b) / (1.0 + max(_norm(Ax), _norm(s), _norm(p.b)))
            rd = _norm(Px + p.q + Atz) / (1.0 + max(_norm(Px), _norm(p.q), _norm(Atz)))
            xPx = float(x @ Px)
            p0 = 0.5 * xPx + float(p.q @ x)
            d0 = -0.5 * xPx - float(p.b @ z)
            gap = abs(p0 - d0)
            rel = gap / max(abs(p0), abs(d0)) if max(abs(p0), abs(d0)) > 0 else 0.0
            cp = cone_defect(p.blocks, s, False)
            cd = cone_defect(p.blocks, z, True)
            return rp <= tol and rd <= tol and cp <= tol and cd <= tol and (gap <= tol or rel <= tol)
        if status == "primal_infeasible":
            if z is None or _norm(z) == 0.0 or _norm(p.b) == 0.0:
                return False
            zz = z / _norm(z)
            a = _norm(p.A[0]) or 1.0
            margin = -float((p.b / _norm(p.b)) @ zz)
            if margin <= tol:
                return False
            lin = _norm(p.Amat.rmatvec(zz)) / a / margin
            cone = cone_defect(p.blocks, zz, True) / margin
            return lin <= tol and cone <= tol
        if status == "dual_infeasible":
            if x is None or _norm(x) == 0.0 or _norm(p.q) == 0.0:
                return False
            xx = x / _norm(x)
            ss = s / _norm(x)
            a = _norm(p.A[0]) or 1.0
            h = _norm(p.P[0]) or 1.0
            margin = -float((p.q / _norm(p.q)) @ xx)
            if margin <= tol:
                return False
            quad = _norm(p.Pmat.matvec(xx)) / h / margin if p.Pmat is not None else 0.0
            lin = _norm(p.Amat.matvec(xx) / a + ss / a) / margin
            cone = cone_defect(p.blocks, ss / a, False) / margin
            return quad <= tol and lin <= tol and cone <= tol
    except Exception:
        return False
    return False
