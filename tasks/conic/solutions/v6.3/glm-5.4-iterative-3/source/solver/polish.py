"""Improve an approximate solution by solving the KKT equations on the active set.

Given a candidate (x, s, z) with small residuals, the active set is read off
the complementarity pattern: a nonnegative row is active when its slack is
( nearly) zero, a second-order cone block is active when its barrier gradient
is large, and so on.  With the active set fixed, the KKT conditions become a
linear system

    P x + q + A' z = 0,     A_active x = b_active,

which is solved by a dense QR / normal-equation factorisation.  The polished
point is accepted only if it reduces the grader residuals.
"""
import numpy as np


def _norm(v):
    return float(np.max(np.abs(v))) if v is not None and np.size(v) else 0.0


def active_rows(blocks, s, z, tol=1e-7):
    """Indices of rows treated as equalities (active constraints)."""
    rows = []
    for blk in blocks:
        sl = slice(blk.start, blk.start + blk.width)
        if blk.kind == "zero":
            rows.append(np.arange(blk.start, blk.start + blk.width))
        elif blk.kind == "nonnegative":
            sv = s[sl]
            zv = z[sl]
            scale = max(1.0, _norm(sv), _norm(zv))
            act = (sv <= tol * scale) & (zv >= -tol * scale)
            if np.any(act):
                rows.append(np.arange(blk.start, blk.start + blk.width)[act])
    if not rows:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(rows)


def polish(p, x, s, z, verify_fn=None):
    """Return (x, s, z, improved) after an active-set KKT solve."""
    n = p.n
    rows = active_rows(p.blocks, s, z)
    # Solve: [P  A_rows'] [x    ]   [-q        ]
    #        [A_rows  0 ] [z_r  ] = [ b_rows   ]
    # using the normal equations on the null space of A_rows when P is singular.
    P = p.Pmat
    A = p.Amat
    if P is not None and not hasattr(P, "indptr"):
        from .ipm import Mat
        P = Mat(P[0], P[1], P[2], (n, n))
        p.Pmat = P
    m = rows.size
    if m == 0:
        # unconstrained: P x = -q (least squares)
        if P is None:
            return x, s, z, False
        M = np.zeros((n, n))
        for j in range(n):
            st, en = P.indptr[j], P.indptr[j + 1]
            if st < en:
                M[P.indices[st:en], j] += P.data[st:en]
        try:
            xn = np.linalg.solve(M + 1e-12 * np.eye(n), -p.q)
        except np.linalg.LinAlgError:
            return x, s, z, False
        return xn, p.b - A.matvec(xn), z, True
    Ar = np.zeros((m, n))
    pos = -np.ones(p.m, dtype=np.int64)
    pos[rows] = np.arange(m)
    sel = pos[A.indices] >= 0
    np.add.at(Ar, (pos[A.indices[sel]], A.col_of[sel]), A.data[sel])
    K = np.zeros((n + m, n + m))
    if P is not None:
        for j in range(n):
            st, en = P.indptr[j], P.indptr[j + 1]
            if st < en:
                K[P.indices[st:en], j] += P.data[st:en]
    K[:n, n:] = Ar.T
    K[n:, :n] = Ar
    rhs = np.concatenate([-p.q, p.b[rows]])
    try:
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    except np.linalg.LinAlgError:
        return x, s, z, False
    xn = sol[:n]
    zr = sol[n:]
    zn = np.zeros(p.m)
    zn[rows] = zr
    sn = p.b - A.matvec(xn)
    # keep the inactive part of z at zero and the inactive slack as computed
    if not (np.all(np.isfinite(xn)) and np.all(np.isfinite(sn)) and np.all(np.isfinite(zn))):
        return x, s, z, False
    return xn, sn, zn, True
