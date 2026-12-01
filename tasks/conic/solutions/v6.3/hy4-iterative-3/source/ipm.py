"""Primal-dual interior-point solver for convex cone programs.

Problem:  min  .5 x'Px + q'x   s.t.  A x + s = b,  s in K.

We use an infeasible-start primal-dual Newton method with the barrier-Hessian
scaling (the generalisation of NT scaling to non-symmetric cones).  For a
log-homogeneous self-concordant barrier Phi on int(K),

    Phi(s*tau) = Phi(s) - nu log tau,
    grad Phi(s)^T s = -nu,   Hess Phi(s) s = -grad Phi(s),

so the central path is z = -mu grad Phi(s) = mu H(s) s with H = Hess Phi(s),
and -grad Phi(s) is always in the dual cone K*.  The dual iterate z is kept as
an INDEPENDENT variable, updated linearly by Newton: this avoids the
catastrophic cancellation in -mu*grad Phi(s) when s approaches the boundary
of a second-order, PSD or exponential cone.

Newton system (zero-cone rows are equalities with free dual multipliers):

    F1 = P x + q + A' z,     F2 = A x + s - b,   s_E = 0,
    dz_B = (z_t - z)_B + mu_t H_B (F2_B + A_B dx),  z_t = -mu_t grad Phi(s)

    [ P + mu_t A_B' H_B A_B    A_E' ] [ dx   ]   [ -F1_t - mu_t A_B' H_B F2_B ]
    [ A_E                      0    ] [ dz_E ] = [ -F2_E                       ]

where F1_t = P x + q + A' z_t.  Both s and z are kept strictly inside their
cones via fraction-to-boundary line searches; F1 and F2 are linear in the
step, so a full step makes them vanish.  Complementarity s'z -> 0 as
mu_t -> 0.
"""
import math
import time

import numpy as np
from scipy import sparse
import scipy.linalg as sla
import scipy.sparse.linalg as spla

from cones import ConeInfo

DENSE_MAX = 2600          # dense normal equations when n is below this
BLOCKW_MAX = 24           # max Hessian block width for sparse KKT path
EULER = math.e


def _maxabs(v):
    return float(np.max(np.abs(v), initial=0.0)) if np.size(v) else 0.0


def _colmax(M, n):
    out = np.zeros(n)
    np.maximum.at(out, M.indices, np.abs(M.data))
    return out


def _scaling(P, q, A, b, ci, enabled=True):
    """Cone-block row scaling r, column scaling e, objective scale c.

    Scaled problem: Ps = c E P E, qs = c E q, As = R A E, bs = R b.
    Inverse map:   x = E xs,  s = R^{-1} ss,  z = R zs / c.
    """
    n, m = q.size, b.size
    if not enabled:
        return np.ones(n), np.ones(m), 1.0
    Ac = A.tocsr().astype(np.float64)
    Pc = P.tocsr().astype(np.float64)
    e = np.ones(n)
    r = np.ones(m)
    try:
        for _ in range(3):
            As = Ac.multiply(r[:, None]).multiply(e[None, :]).tocsr()
            Ps = Pc.multiply(e[:, None]).multiply(e[None, :]).tocsr()
            col = np.zeros(n)
            if As.nnz:
                col = _colmax(As, n)
            if Ps.nnz:
                col = np.maximum(col, _colmax(Ps, n))
            col = np.maximum(col, np.abs(q * e))
            de = np.clip(1.0 / np.sqrt(np.maximum(1.0, col)), 1e-4, 1e4)
            e = e * de
            As = Ac.multiply(r[:, None]).multiply(e[None, :]).tocsr()
            bs = b * r
            Aabs = abs(As).tocsr()
            for blk in ci.blocks:
                sl = slice(blk["start"], blk["stop"])
                sub = Aabs[sl]
                mx = float(sub.data.max()) if sub.nnz else 0.0
                mx = max(mx, float(np.abs(bs[sl]).max(initial=0.0)))
                dr = min(max(1.0 / math.sqrt(max(1.0, mx)), 1e-4), 1e4)
                r[sl] *= dr
        qs = q * e
        Ps = Pc.multiply(e[:, None]).multiply(e[None, :]).tocsr()
        bs = b * r
        pm = float(np.abs(Ps.data).max(initial=0.0)) if Ps.nnz else 0.0
        c = 1.0 / max(1.0, float(np.abs(qs).max(initial=0.0)), pm,
                      float(np.abs(bs).max(initial=0.0)))
    except Exception:
        return np.ones(n), np.ones(m), 1.0
    if not (np.isfinite(e).all() and np.isfinite(r).all() and math.isfinite(c)):
        return np.ones(n), np.ones(m), 1.0
    return e, r, c


def _block_matrices(As, ci, bar_blocks):
    out = []
    for k in bar_blocks:
        blk = ci.blocks[k]
        sl = slice(blk["start"], blk["stop"])
        Ak = As[sl].tocsr()
        out.append((k, blk["width"], sl, Ak))
    return out


def _dual_view(ci, z):
    """Map z (in K*) to a vector in K, blockwise (identity except exp cones)."""
    out = z.copy()
    for k, b in enumerate(ci.blocks):
        if b["type"] == "exponential":
            st = b["start"]
            out[st] = -z[st + 1]
            out[st + 1] = -z[st]
            out[st + 2] = EULER * z[st + 2]
    return out


def solve_conic(P, q, A, b, cones, offset=0.0, deadline=None, max_iter=60,
                verbose=False):
    """Solve a conic program.  Returns {'status','x','s','z'} (original coords).

    `deadline` is an absolute time.monotonic() value.  Never raises.
    """
    n, m = q.size, b.size
    ci = ConeInfo(cones)
    zero = np.asarray(ci.zero_rows, dtype=np.int64)
    mE = zero.size
    isbar = np.ones(m, dtype=bool)
    isbar[zero] = False
    bar_rows = np.flatnonzero(isbar)
    bar_blocks = [k for k, blk in enumerate(ci.blocks) if blk["type"] != "zero"]
    nu = max(1.0, float(ci.nu))

    best = None
    best_score = float("inf")
    e, r, c = np.ones(n), np.ones(m), 1.0
    Ps = qs = As = bs = None
    try:
        e, r, c = _scaling(P, q, A, b, ci)
        E = sparse.diags(e, format="csr")
        R = sparse.diags(r, format="csr")
        As = (R @ A @ E).tocsr()
        Ps = (c * (E @ P @ E)).tocsr()
        qs = c * (e * q)
        bs = r * b
        Pdense = Ps.toarray() if n <= DENSE_MAX else None
        A_E = As[zero].tocsr() if mE else None
        AEdense = A_E.toarray() if mE else None

        blocks = _block_matrices(As, ci, bar_blocks) if n <= 20000 else []
        use_dense = (n <= DENSE_MAX and len(blocks) > 0)
        small_blocks = all(w <= BLOCKW_MAX for _, w, _, _ in blocks)
        sparse_path_ok = (not use_dense) and small_blocks and len(blocks) > 0

        s = ci.initial_point()
        mu = 1.0
        mu_min = 2e-12 / nu
        z = -mu * ci.gradient(s)
        z[zero] = 0.0
        sigma = 0.22
        At = As.T.tocsr()

        # Good initial point: solve a weighted least-squares KKT fit so that
        # primal and dual residuals start small (otherwise the first Newton
        # steps are huge and the fraction-to-boundary step collapses).
        try:
            wp = np.ones(m)
            if mE:
                wp[zero] = 1e4
            rhs_p = (bs - s) * wp
            WA = As.multiply(wp[:, None]).tocsr()
            x0, *_ = spla.lsqr(WA, rhs_p, atol=1e-14, btol=1e-14, iter_lim=400)
            x = np.asarray(x0, dtype=np.float64)
            if not np.isfinite(x).all():
                x = np.zeros(n)
            if mE:
                r_d = Ps @ x + qs + At @ z
                dl0, *_ = sla.lstsq(AEdense.T, -r_d, check_finite=False)
                z = z.copy()
                z[zero] = dl0
        except Exception:
            x = np.zeros(n)

        Kdense = None
        if use_dense:
            Kdense = np.zeros((n + mE, n + mE))
            if mE:
                Kdense[:n, n:] = AEdense.T
                Kdense[n:, :n] = AEdense

        for it in range(max_iter):
            if deadline is not None and time.monotonic() > deadline:
                break
            g = ci.gradient(s)
            F1 = Ps @ x + qs + At @ z
            F2 = As @ x + s - bs
            fscale = 1.0 + max(_maxabs(F1), _maxabs(F2),
                              _maxabs(qs), _maxabs(bs))
            fnorm = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
            gap = max(0.0, float(s @ z))
            p0s = 0.5 * float(x @ (Ps @ x)) + float(qs @ x)
            gap_ok = gap <= 3e-10 * (1.0 + abs(p0s))
            if verbose:
                print("it %d mu %.2e |F| %.3e |F1| %.3e |F2| %.3e gap %.3e" %
                      (it, mu, fnorm, _maxabs(F1), _maxabs(F2), gap), flush=True)
            quality = max(fnorm / (1e-9 * fscale),
                          gap / (3e-10 * (1.0 + abs(p0s))))
            if quality < best_score and np.isfinite(quality):
                best_score = quality
                best = (x.copy(), s.copy(), z.copy(), mu)
            if fnorm <= 1e-10 * fscale and gap_ok:
                break

            # complementarity-driven predictor schedule
            mu_cur = max(gap / nu, 1e-16)
            mu_t = max(min(mu_cur * sigma, mu_cur), mu_min)
            zt0 = np.where(isbar, -mu_t * g, 0.0)
            zt0[zero] = z[zero]
            F1t = Ps @ x + qs + At @ zt0
            rhs_E = -F2[zero] if mE else np.empty(0)
            HVlist = []

            # ---- assemble Newton system ----
            solved = False
            if use_dense:
                M = Pdense.copy()
                AHF2 = np.zeros(n)
                for k, w, sl, Ak in blocks:
                    Akd = Ak.toarray()
                    V = np.empty((w, n + 1))
                    V[:, :n] = Akd
                    V[:, n] = F2[sl]
                    try:
                        HV = ci.block_hessian_apply(k, s, V)
                    except Exception:
                        HV = None
                    if HV is None or not np.isfinite(HV).all():
                        break
                    HVlist.append((k, sl, HV))
                    M += mu_t * (Ak.T @ HV[:, :n])
                    AHF2 += mu_t * (Ak.T @ HV[:, n])
                else:
                    M.flat[::n + 1] += 1e-12 * max(1.0, float(np.abs(M).max(initial=0.0)))
                    rhs_x = -F1t - AHF2
                    K = Kdense.copy()
                    K[:n, :n] = M
                    d2vals = (0.0, 1e-11, 1e-8, 1e-6) if mE else (0.0,)
                    lu = None
                    for d2 in d2vals:
                        if mE and d2:
                            K[n:, n:] = -d2 * np.eye(mE)
                        try:
                            lu = sla.lu_factor(K, check_finite=False)
                            break
                        except Exception:
                            continue
                    if lu is None:
                        break
                    try:
                        sol = sla.lu_solve(lu, np.concatenate([rhs_x, rhs_E]),
                                           check_finite=False)
                    except Exception:
                        break
                    if not np.isfinite(sol).all():
                        break
                    dx = sol[:n]
                    dzE = sol[n:]
                    ds = -F2 - As @ dx
                    ds[zero] = 0.0
                    dz = zt0 - z
                    for k, sl, HV in HVlist:
                        dz[sl] += mu_t * (HV[:, :n] @ dx + HV[:, n])
                    dz[zero] = dzE
                    solved = True
            elif sparse_path_ok:
                Bs = []
                for k, w, sl, Ak in blocks:
                    Hk = ci.block_hessian_apply(k, s, np.eye(w))
                    try:
                        Dk = np.linalg.inv(mu_t * Hk)
                    except Exception:
                        Dk = np.eye(w) / mu_t
                    Bs.append(sparse.csr_matrix(-Dk))
                if not Bs:
                    break
                D = sparse.block_diag(Bs, format="csr")
                A_B = As[bar_rows].tocsr()
                rows = [[Ps + 1e-12 * sparse.eye(n, format="csr"), A_B.T,
                         A_E.T if mE else sparse.csr_matrix((n, 0))],
                        [A_B, D, sparse.csr_matrix((len(bar_rows), mE))],
                        [A_E if mE else sparse.csr_matrix((0, n)),
                         sparse.csr_matrix((mE, len(bar_rows))),
                         -1e-10 * sparse.eye(mE, format="csr")]]
                K = sparse.bmat(rows, format="csc")
                rhs = np.concatenate([-F1t, -F2[bar_rows], rhs_E])
                try:
                    lu = spla.splu(K)
                    sol = lu.solve(rhs)
                except Exception:
                    break
                if not np.isfinite(sol).all():
                    break
                dx = sol[:n]
                dyB = sol[n:n + len(bar_rows)]
                dzE = sol[n + len(bar_rows):] if mE else np.empty(0)
                ds = -F2 - As @ dx
                ds[zero] = 0.0
                dz = zt0 - z
                dz[bar_rows] += dyB
                dz[zero] = dzE
                solved = True
            if not solved:
                break

            # ---- fraction-to-boundary line search (both cones) ----
            try:
                amax_s = ci.step_limit(s, ds)
                zk = _dual_view(ci, z)
                dzk = _dual_view(ci, dz)
                amax_z = ci.step_limit(zk, dzk)
            except Exception:
                amax_s = amax_z = 1.0
            amax = min(amax_s, amax_z)
            if not math.isfinite(amax) or amax <= 0:
                amax = 1.0
            alpha = min(1.0, 0.995 * amax)
            gscale = 1.0 + abs(p0s)
            base_merit = fnorm / fscale + gap / gscale
            accepted = False
            for _ls in range(30):
                xt = x + alpha * dx
                st = s + alpha * ds
                zt = z + alpha * dz
                st[zero] = 0.0
                if not ci.interior(st) or not ci.interior(_dual_view(ci, zt)):
                    alpha *= 0.5
                    continue
                F1tt = Ps @ xt + qs + At @ zt
                F2tt = As @ xt + st - bs
                ft = math.sqrt(float(F1tt @ F1tt) + float(F2tt @ F2tt))
                gt = float(st @ zt)
                merit = ft / fscale + max(0.0, gt) / gscale
                if np.isfinite(merit) and (
                        merit <= (1.0 - 0.05 * alpha) * base_merit + 1e-15
                        or ft <= 1e-13 * fscale and gt <= gap + 1e-13):
                    accepted = True
                    break
                alpha *= 0.5
            if verbose:
                print("    alpha %.4g amax %.4g accepted %s" %
                      (alpha, amax, accepted), flush=True)
            if not accepted or alpha < 1e-10:
                break
            x = x + alpha * dx
            s = s + alpha * ds
            z = z + alpha * dz
            s[zero] = 0.0
            mu = mu_t
            if not (np.isfinite(x).all() and np.isfinite(s).all()
                    and np.isfinite(z).all()):
                break

        return _finish(best, e, r, c, ci, Ps, qs, As, bs, isbar, zero, offset,
                       deadline)
    except Exception:
        return _fallback(best, e, r, c, ci, Ps, qs, As, bs,
                         isbar, zero, offset, deadline)


def _assemble_candidate(best, e, r, c, ci, isbar, zero, Ps=None, qs=None,
                        As=None, bs=None):
    """Map scaled iterate back to original coordinates, polish free duals."""
    if best is None:
        return None
    xs, ss, zs, mu = best
    if not (np.isfinite(xs).all() and np.isfinite(ss).all()
            and np.isfinite(zs).all()):
        return None
    if Ps is not None and As is not None and zero.size:
        r1 = Ps @ xs + qs + As.T @ zs
        AE = As[zero].toarray()
        try:
            dlam, *_ = sla.lstsq(AE.T, -r1, check_finite=False)
            r1b = r1 + AE.T @ dlam
            if _maxabs(r1b) < _maxabs(r1):
                zs = zs.copy()
                zs[zero] = zs[zero] + dlam
        except Exception:
            pass
    x = e * xs
    s = ss / r
    z = r * zs / c
    return x, s, z


def _fallback(best, e, r, c, ci, Ps, qs, As, bs, isbar, zero, offset, deadline):
    out = _assemble_candidate(best, e, r, c, ci, isbar, zero, Ps, qs, As, bs)
    if out is None:
        return {"status": "unresolved", "x": None, "s": None, "z": None}
    return {"status": "solved", "x": out[0], "s": out[1], "z": out[2]}


def _finish(best, e, r, c, ci, Ps, qs, As, bs, isbar, zero, offset, deadline):
    return _fallback(best, e, r, c, ci, Ps, qs, As, bs, isbar, zero,
                     offset, deadline)
