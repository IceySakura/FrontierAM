"""Black-box Gaussian cubature for piecewise smooth functions (see theory/THEORY.md, section "Algorithm")."""
from __future__ import annotations

import math
import sys
import time

import numpy as np

from scipy.special import ndtr
from scipy.special import ndtri
from scipy.stats import qmc
from cubcore import BudgetError, Evaluator, log, sobol_normal, orth_complement, phi, gauss_legendre, truncated_gauss_rules

T_MAX = 7.5
GRID = None          # search grid along lines in support mode (set per instance)
BASIS_MODE = 'stein'
JUMP_BASIS = 'stein'
RARE_MODE = 'auto'
RARE_IS = False
SMOOTH_MODE = 'seq'
NG_BUDGET = 1100
KINK_STEIN = 0.0
COMPLETE_BASIS = False
RARE_DECISION = 'aggressive'
RARE_POINTS = 'auto'


# ----------------------------------------------------------------------------------------------------------------
# baseline: RQMC (scrambled Sobol') in a given orthonormal basis

def rqmc_in_basis(ev, basis, n, rng):
    Xn = sobol_normal(n, basis.shape[1], rng)
    P = Xn @ basis.T
    v = ev(P)
    return float(np.mean(v)), v


def gradient_cov(ev, d, Z, h=1e-4, fZ=None):
    """Forward-difference gradients at the rows of Z (d points each, plus the base values unless fZ is given)
    -> E[grad grad^T] estimate."""
    n = len(Z)
    if fZ is None:
        P = np.concatenate([Z, (Z[:, None, :] + h * np.eye(d)[None, :, :]).reshape(-1, d)])
        v = ev(P)
        f0 = v[:n]
        vv = v[n:]
    else:
        f0 = np.asarray(fZ, float)
        vv = ev((Z[:, None, :] + h * np.eye(d)[None, :, :]).reshape(-1, d))
    G = (vv.reshape(n, d) - f0[:, None]) / h
    return G.T @ G / n, G, f0


# ----------------------------------------------------------------------------------------------------------------
# pre-integration for functions that vanish outside an interval along the line (options-like)

def bisect_boundaries(ev, Y, u, lo, hi, nsteps, positive_side_hi):
    """Batched bisection for a boundary between a zero point and a positive point on each line.
    positive_side_hi[i]: True if f(lo)=0, f(hi)>0; returns refined (lo, hi)."""
    lo = lo.copy(); hi = hi.copy()
    for _ in range(nsteps):
        mid = 0.5 * (lo + hi)
        v = ev(Y + mid[:, None] * u[None, :])
        pos = v != 0
        # if positive side is hi: positive mid -> move hi, else move lo
        move_hi = np.where(positive_side_hi, pos, ~pos)
        hi = np.where(move_hi, mid, hi)
        lo = np.where(move_hi, lo, mid)
    return lo, hi


def find_runs(nz):
    """Maximal runs of True in each row of a boolean matrix -> arrays (line, k0, k1)."""
    n, K = nz.shape
    pad = np.zeros((n, 1), bool)
    x = np.concatenate([pad, nz, pad], axis=1).astype(np.int8)
    dx = np.diff(x, axis=1)
    li0, k0 = np.nonzero(dx == 1)
    li1, k1 = np.nonzero(dx == -1)
    # rows sorted, starts and ends alternate within each row
    return li0, k0, k1 - 1


def line_integrals_support(ev, Y, u, K=11, kink_tol=2e-3, jump_tol=2e-5, ngauss=16, T=T_MAX):
    """For each line y + t u: integral of f phi over the runs where f != 0 (detected on a K-point grid,
    boundaries refined by bisection, truncated-Gauss rule on each run)."""
    n, d = Y.shape
    tg = np.linspace(-T, T, K) if GRID is None else GRID
    K = len(tg)
    P = (Y[:, None, :] + tg[None, :, None] * u[None, None, :]).reshape(-1, d)
    V = ev(P).reshape(n, K)
    nz = V != 0
    li, k0, k1 = find_runs(nz)
    out = np.zeros(n)
    if len(li) == 0:
        return out
    a = np.where(k0 > 0, tg[k0], -np.inf).astype(float)
    b = np.where(k1 < K - 1, tg[k1], np.inf).astype(float)
    hasL = k0 > 0
    hasR = k1 < K - 1
    lo = np.concatenate([tg[np.maximum(k0 - 1, 0)][hasL], tg[k1][hasR]])
    hi = np.concatenate([tg[k0][hasL], tg[np.minimum(k1 + 1, K - 1)][hasR]])
    pos_hi = np.concatenate([np.ones(hasL.sum(), bool), np.zeros(hasR.sum(), bool)])
    lines = np.concatenate([li[hasL], li[hasR]])
    fpos = np.concatenate([V[li[hasL], k0[hasL]], V[li[hasR], k1[hasR]]])
    if len(lo):
        Yb = Y[lines]
        width = hi - lo
        scale = np.abs(fpos)
        # kink phase: bisect until width < kink_tol
        while True:
            act = (hi - lo) > kink_tol
            if not act.any():
                break
            ia = np.nonzero(act)[0]
            mid = 0.5 * (lo[ia] + hi[ia])
            v = ev(Yb[ia] + mid[:, None] * u[None, :])
            pos = v != 0
            mv = np.where(pos_hi[ia], pos, ~pos)
            hi[ia] = np.where(mv, mid, hi[ia])
            lo[ia] = np.where(mv, lo[ia], mid)
            fpos[ia] = np.where(pos, v, fpos[ia])
        # jump detection: value at the nonzero end not small compared with a kink of this run
        jump = np.abs(fpos) > 0.02 * scale + 1e-300
        while True:
            act = jump & ((hi - lo) > jump_tol)
            if not act.any():
                break
            ia = np.nonzero(act)[0]
            mid = 0.5 * (lo[ia] + hi[ia])
            v = ev(Yb[ia] + mid[:, None] * u[None, :])
            pos = v != 0
            mv = np.where(pos_hi[ia], pos, ~pos)
            hi[ia] = np.where(mv, mid, hi[ia])
            lo[ia] = np.where(mv, lo[ia], mid)
        nl = hasL.sum()
        a[hasL] = 0.5 * (lo[:nl] + hi[:nl])
        b[hasR] = 0.5 * (lo[nl:] + hi[nl:])
        line_integrals_support.stats = {'jump_frac': float(np.mean(jump)), 'nb': len(jump)}
    else:
        line_integrals_support.stats = {'jump_frac': 0.0, 'nb': 0}
    out_c = run_integrals(ev, Y[li], u, a, b, ngauss)
    line_integrals_support.stats['const_frac'] = float(np.mean(run_integrals.last_const)) if len(li) else 0.0
    np.add.at(out, li, out_c)
    return out


def run_integrals(ev, Yr, u, a, b, ngauss):
    """Integral of f phi over [a_i, b_i] on lines Yr_i + t u: a 2-node probe detects runs where f is constant
    (exact with one value); the others use the ngauss-node truncated-Gaussian Gauss rule."""
    d = Yr.shape[1]
    X2, W2 = truncated_gauss_rules(a, b, 2)
    V2 = ev((Yr[:, None, :] + X2[:, :, None] * u[None, None, :]).reshape(-1, d)).reshape(X2.shape)
    const = np.abs(V2[:, 0] - V2[:, 1]) <= 1e-12 * (np.abs(V2[:, 0]) + 1e-300)
    res = np.sum(W2 * V2, axis=1)
    run_integrals.last_const = const
    ia = np.nonzero(~const)[0]
    if len(ia):
        X, W = truncated_gauss_rules(a[ia], b[ia], ngauss)
        VV = ev((Yr[ia][:, None, :] + X[:, :, None] * u[None, None, :]).reshape(-1, d)).reshape(X.shape)
        res[ia] = np.sum(W * VV, axis=1)
    return res


def line_integrals_halfline(ev, Y, u, ahat, width, kink_tol=2e-3, jump_tol=2e-5, ngauss=16, T=T_MAX, side=1):
    """Lines whose support is a single half-line [a, inf) (side=1) or (-inf, a] (side=-1) with a predicted
    boundary ahat +- width; lines where the predicted bracket fails fall back to the grid integrator."""
    n, d = Y.shape
    lo = ahat - width
    hi = ahat + width
    v = ev(np.concatenate([Y + lo[:, None] * u[None, :], Y + hi[:, None] * u[None, :]])).reshape(2, n)
    if side == 1:
        ok = (v[0] == 0) & (v[1] != 0)
    else:
        ok = (v[0] != 0) & (v[1] == 0)
    out = np.zeros(n)
    bad = np.nonzero(~ok)[0]
    if len(bad):
        out[bad] = line_integrals_support(ev, Y[bad], u, ngauss=ngauss, T=T)
    ia = np.nonzero(ok)[0]
    if len(ia) == 0:
        return out, len(bad)
    Yb, lo, hi = Y[ia], lo[ia], hi[ia]
    fpos = v[1, ia] if side == 1 else v[0, ia]
    pos_hi = np.full(len(ia), side == 1)
    scale = np.abs(fpos)
    while True:
        act = (hi - lo) > kink_tol
        if not act.any():
            break
        j = np.nonzero(act)[0]
        mid = 0.5 * (lo[j] + hi[j])
        vv = ev(Yb[j] + mid[:, None] * u[None, :])
        pos = vv != 0
        mv = np.where(pos_hi[j], pos, ~pos)
        hi[j] = np.where(mv, mid, hi[j])
        lo[j] = np.where(mv, lo[j], mid)
        fpos[j] = np.where(pos, vv, fpos[j])
    jump = np.abs(fpos) > 0.02 * scale + 1e-300
    while True:
        act = jump & ((hi - lo) > jump_tol)
        if not act.any():
            break
        j = np.nonzero(act)[0]
        mid = 0.5 * (lo[j] + hi[j])
        vv = ev(Yb[j] + mid[:, None] * u[None, :])
        pos = vv != 0
        mv = np.where(pos_hi[j], pos, ~pos)
        hi[j] = np.where(mv, mid, hi[j])
        lo[j] = np.where(mv, lo[j], mid)
    a = 0.5 * (lo + hi)
    if side == 1:
        A, B = a, np.full(len(a), np.inf)
    else:
        A, B = np.full(len(a), -np.inf), a
    out[ia] = run_integrals(ev, Yb, u, A, B, ngauss)
    return out, len(bad)


def runs_on_grid(ev, Y, u, K=11, T=T_MAX):
    tg = np.linspace(-T, T, K) if GRID is None else GRID
    K = len(tg)
    V = ev((Y[:, None, :] + tg[None, :, None] * u[None, None, :]).reshape(-1, Y.shape[1])).reshape(len(Y), K)
    return find_runs(V != 0), V


class PreintUnsuitable(RuntimeError):
    pass


def preint_support(ev, d, rng, u, B, pos_frac=1.0, pilot=48, nfit=6, ref=None, **kw):
    """Pre-integration along u, outer scrambled Sobol' in the basis B of u-perp; batches sized to the budget.
    A pilot batch learns the run structure; if every line has one half-line run, later batches use a predicted
    bracket for the boundary (linear model in the first outer coordinates)."""
    start = ev.used
    Xp = sobol_normal(pilot, d - 1, rng)
    Yp = Xp @ B.T
    vals = [line_integrals_support(ev, Yp, u, **kw)]
    cost = (ev.used - start) / pilot
    frac_lines = float(np.mean(vals[0] != 0))
    if frac_lines < 0.5 * pos_frac:
        raise PreintUnsuitable(f'pilot lines with support {frac_lines:.3f} < half the positive fraction {pos_frac:.3f}')
    if ref is not None:
        # consistency with the exploration estimate (catches supports thinner than the search grid)
        m0, se0 = ref
        sep = float(np.std(vals[0]) / math.sqrt(pilot))
        if abs(float(np.mean(vals[0])) - m0) > 3.0 * math.hypot(se0, sep) + 1e-12 * abs(m0):
            raise PreintUnsuitable(f'pilot estimate {np.mean(vals[0]):.5g} inconsistent with exploration {m0:.5g} '
                                   f'(se {math.hypot(se0, sep):.3g})')
    st = getattr(line_integrals_support, 'stats', {})
    log(f'  pilot: boundaries {st.get("nb")}, jump fraction {st.get("jump_frac", 0):.2f}, '
        f'constant runs {st.get("const_frac", 0):.2f}')
    if st.get('jump_frac', 0) > 0.05 and st.get('const_frac', 0) < 0.5:
        raise PreintUnsuitable('jumps on top of a non-constant payoff (barrier-type): RQMC is preferable')
    ests, wts = [float(np.mean(vals[0]))], [pilot]
    # learn the boundary of half-line runs from the pilot (cheap extra bisection on the pilot lines)
    (li, k0, k1), V = runs_on_grid(ev, Yp, u)
    K = V.shape[1]
    mode = None
    if len(li) and len(np.unique(li)) == len(li) and len(li) >= 0.9 * pilot:
        if np.all(k1 == K - 1) and np.all(k0 > 0):
            mode = 1
        elif np.all(k0 == 0) and np.all(k1 < K - 1):
            mode = -1
    if mode is not None:
        tg = np.linspace(-T_MAX, T_MAX, K) if GRID is None else GRID
        if mode == 1:
            lo, hi = tg[k0 - 1], tg[k0]
        else:
            lo, hi = tg[k1], tg[k1 + 1]
        Ys = Yp[li]
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            vv = ev(Ys + mid[:, None] * u[None, :])
            pos = vv != 0
            mv = pos if mode == 1 else ~pos
            hi = np.where(mv, mid, hi)
            lo = np.where(mv, lo, mid)
        a = 0.5 * (lo + hi)
        Xf = np.column_stack([np.ones(len(li)), Xp[li][:, :nfit]])
        coef, *_ = np.linalg.lstsq(Xf, a, rcond=None)
        res = a - Xf @ coef
        sig = float(np.sqrt(np.sum(res ** 2) / max(len(a) - Xf.shape[1], 1)))
        width = max(5 * sig, 0.02)
        log(f'half-line mode {mode}: boundary model resid {sig:.4f} width {width:.3f}')
    if mode is not None:
        cost_fast = 2 + math.log2(2 * width / 2e-3) + 18 + 0.5 * math.log2(2e-3 / 2e-5) + 0.5
    while True:
        c = cost if mode is None else cost_fast
        m = int(math.floor(math.log2(max(ev.left / (1.08 * c), 1))))
        if m < 5:
            break
        n = 2 ** min(m, 14)
        X = sobol_normal(n, d - 1, rng)
        s0 = ev.used
        try:
            if mode is None:
                v = line_integrals_support(ev, X @ B.T, u, **kw)
            else:
                ahat = np.column_stack([np.ones(n), X[:, :nfit]]) @ coef
                v, nbad = line_integrals_halfline(ev, X @ B.T, u, ahat, width, side=mode)
                cost_fast = (ev.used - s0) / n
                log(f'  batch {n}: fallback lines {nbad}, cost/line {cost_fast:.1f}')
        except BudgetError:
            log(f'  batch {n}: budget exhausted, batch discarded')
            break
        vals.append(v)
        ests.append(float(np.mean(v))); wts.append(n)
    wts = np.array(wts, float)
    wq = wts ** 2
    est = float(np.sum(wq * np.array(ests)) / np.sum(wq))
    return est, np.concatenate(vals), ests, list(wts)


# ----------------------------------------------------------------------------------------------------------------

def rqmc_batches(ev, basis, total, rng, min_batch=64):
    """Spend `total` points on scrambled Sobol' batches of decreasing power-of-two sizes in the given basis;
    combine the batch means with weights n^1.5 (between the MC (n) and smooth-RQMC (n^2) error laws)."""
    ests, wts = [], []
    left = total
    while left >= min_batch:
        n = 2 ** int(math.floor(math.log2(left)))
        try:
            est, _ = rqmc_in_basis(ev, basis, n, rng)
        except BudgetError:
            break
        ests.append(est); wts.append(n ** 1.5)
        left -= n
    if not ests:
        return None
    return float(np.dot(ests, wts) / np.sum(wts))


def detect_rare(f0):
    """Indices of 'rare jump' hits: a small cluster of nearly equal values far above the bulk."""
    med = float(np.median(f0))
    mad = float(np.median(np.abs(f0 - med))) + 1e-12
    top = float(np.max(f0))
    thr = med + max(30 * mad, 0.4 * (top - med))
    hit = f0 > thr
    k = int(hit.sum())
    if k < 2 or k > 0.05 * len(f0):
        return None
    hv = f0[hit]
    gap = float(hv.min() - np.max(f0[~hit]))
    spread = float(hv.max() - hv.min())
    if gap <= 0 or spread > 0.25 * (hv.min() - med) or gap < 10 * (np.max(f0[~hit]) - med + mad):
        return None
    return hit, 0.5 * (hv.min() + np.max(f0[~hit])), float(np.median(hv) - med)


def bisect_level(ev, Y, u, lo, hi, thr, nsteps, inside_hi):
    """Batched bisection for the crossing of the level f = thr between t=lo and t=hi on lines Y + t u;
    inside_hi[i]: f >= thr at hi (else at lo)."""
    lo = lo.copy(); hi = hi.copy()
    for _ in range(nsteps):
        mid = 0.5 * (lo + hi)
        v = ev(Y + mid[:, None] * u[None, :])
        ins = v >= thr
        mv = np.where(inside_hi, ins, ~ins)
        hi = np.where(mv, mid, hi)
        lo = np.where(mv, lo, mid)
    return 0.5 * (lo + hi)


def rare_line_masses(ev, Y, u, thr, tprobe, nbis=14, tfar=8.0, textra=None):
    """For each line y + t u: Gaussian mass sum (Phi(t2) - Phi(t1)) of the runs where f >= thr, found on the probe
    grid tprobe and refined by bisection (runs touching the probe range are extended to t = 0 / t = tfar)."""
    n, d = Y.shape
    K = len(tprobe)
    V = ev((Y[:, None, :] + tprobe[None, :, None] * u[None, None, :]).reshape(-1, d)).reshape(n, K)
    li, k0, k1 = find_runs(V >= thr)
    out = np.zeros(n)
    rare_line_masses.last = (np.full(n, np.nan), np.full(n, np.nan))
    if textra is not None:
        # lines without a run on the grid: probe the predicted chord midpoint (catches short chords)
        has = np.zeros(n, bool); has[li] = True
        cand = np.nonzero(~has)[0]
        if len(cand):
            te = np.clip(textra[cand], tprobe[0] - 1.0, tprobe[-1] + 1.0)
            ve = ev(Y[cand] + te[:, None] * u[None, :])
            ins = ve >= thr
            if ins.any():
                ci = cand[ins]; tc = te[ins]
                kb = np.searchsorted(tprobe, tc)            # grid probes around tc are outside (no grid hit)
                lo1 = np.where(kb > 0, tprobe[np.maximum(kb - 1, 0)], tc - 1.0)
                hi2 = np.where(kb < K, tprobe[np.minimum(kb, K - 1)], tc + 1.0)
                lo1 = np.minimum(lo1, tc - 1e-9); hi2 = np.maximum(hi2, tc + 1e-9)
                e1 = bisect_level(ev, Y[ci], u, lo1, tc.copy(), thr, nbis, np.ones(len(ci), bool))
                e2 = bisect_level(ev, Y[ci], u, tc.copy(), hi2, thr, nbis, np.zeros(len(ci), bool))
                out[ci] += ndtr(e2) - ndtr(e1)
    if len(li) == 0:
        return out, 0
    # lower ends
    lo = np.where(k0 > 0, tprobe[np.maximum(k0 - 1, 0)], min(0.0, tprobe[0] - 2.0))
    hi = tprobe[k0]
    t1 = bisect_level(ev, Y[li], u, lo, hi, thr, nbis, np.ones(len(li), bool))
    # upper ends: if the run reaches the last probe, check the far point
    lo2 = tprobe[k1]
    hi2 = np.where(k1 < K - 1, tprobe[np.minimum(k1 + 1, K - 1)], tfar)
    t2 = np.full(len(li), np.inf)
    ext = k1 == K - 1
    if ext.any():
        vfar = ev(Y[li[ext]] + tfar * u[None, :])
        far_in = vfar >= thr
        idx = np.nonzero(ext)[0]
        t2[idx[far_in]] = np.inf
        need = np.ones(len(li), bool)
        need[idx[far_in]] = False
    else:
        need = np.ones(len(li), bool)
    if need.any():
        ia = np.nonzero(need)[0]
        t2[ia] = bisect_level(ev, Y[li[ia]], u, lo2[ia], hi2[ia], thr, nbis, np.zeros(len(ia), bool))
    mass = ndtr(t2) - ndtr(t1)
    np.add.at(out, li, mass)
    T1 = np.full(n, np.nan); T2 = np.full(n, np.nan)
    first = np.unique(li, return_index=True)[1]
    T1[li[first]] = t1[first]; T2[li[first]] = np.where(np.isfinite(t2[first]), t2[first], np.nan)
    rare_line_masses.last = (T1, T2)
    return out, len(li)


def rare_mode(ev, d, rng, Zs, fs, thr, c, basis, state):
    """Rare-jump mode. Zs, fs: N(0, I) points evaluated so far. f = [f - c 1{f>=thr}] + c 1_R.
    1. cross-entropy stage: 1024 RQMC points from N(mu, I) (mu = centroid of the hits);
    2. conditional mean/covariance of R from all hits (balance-heuristic weights) -> direction u, constrained
       directions of R in u-perp (smallest conditional variance first);
    3. a 64-line pilot of c E_y[mass of R on y + t u] (y from a defensive mixture of N(0, I) and a Gaussian fitted to
       the hits) decides between line mode and point mode (variance x cost);
    4. point mode: balance-heuristic estimate of E[f] over all N(0, I) and N(mu, I) points (+ more RQMC points);
       line mode: smooth part from the N(0, I) points, rare part from the lines."""
    hit = fs >= thr
    mu = Zs[hit].mean(axis=0)
    nce = 1024
    Zq = sobol_normal(nce, d, rng) @ basis.T + mu
    fq = ev(Zq)
    comps = [(np.zeros(d), len(Zs)), (mu, nce)]
    allZ = np.concatenate([Zs, Zq]); allf = np.concatenate([fs, fq])
    Ntot = len(allZ)

    def mix_ratio(Z):
        r = np.zeros(len(Z))
        for m_, nc in comps:
            r += (nc / Ntot) * np.exp(Z @ m_ - 0.5 * m_ @ m_)
        return r

    h = allf >= thr
    Zh = allZ[h]
    wh = 1.0 / mix_ratio(Zh)
    wn = wh / wh.sum()
    mc = wn @ Zh
    Xc = Zh - mc
    Sc = (Xc * wn[:, None]).T @ Xc
    neff = 1.0 / np.sum(wn ** 2)
    # free directions of R (conditional variance ~ 1, e.g. a cylinder's axes) carry no mean: project them out of mc
    # constrained subspace of R from the unweighted covariance of the hits (all proposals have identity covariance,
    # so free directions keep variance ~1 there, with much less noise than the weighted estimate)
    Su = np.cov(Zh.T) if len(Zh) > d else np.eye(d)
    wc, Vc = np.linalg.eigh(Su)
    thr_free = 1.0 - 4.0 * math.sqrt(2.0 / max(len(Zh), 2))   # free directions: variance 1 +- sampling noise
    cons = Vc[:, wc < max(thr_free, 0.2)]
    log(f'  rare: hit variances {np.round(np.sort(wc)[:5], 3)} ... {np.round(np.sort(wc)[-3:], 3)}, '
        f'{cons.shape[1]} constrained')
    if 0 < cons.shape[1] < d and len(Zh) >= 2 * d:
        mcp = cons @ (cons.T @ mc)
        if np.linalg.norm(mcp) > 0.9 * np.linalg.norm(mc):
            mc = mcp
            log(f'  rare: centroid projected on the {cons.shape[1]}-dim constrained subspace')
    u = mc / np.linalg.norm(mc)
    Pp = np.eye(d) - np.outer(u, u)
    lam_s = min(1.0, neff / (1.5 * d))
    Sp = Pp @ (lam_s * Sc + (1 - lam_s) * np.eye(d)) @ Pp
    ws, Vs = np.linalg.eigh(Sp)
    keep = np.argsort(np.abs(Vs.T @ u))[:d - 1]
    ws, Vs = ws[keep], Vs[:, keep]
    order = np.argsort(ws)
    ws, Vs = ws[order], Vs[:, order]
    th = Zh @ u
    tlo = float(np.quantile(th, 0.01)); thi = float(np.quantile(th, 0.99))
    tprobe = np.arange(max(tlo - 0.5, 0.0), thi + 0.5 + 1e-9, 0.25)
    log(f'  rare: hits {h.sum()} (CE {int((fq >= thr).sum())}/{nce}), neff {neff:.1f}, |mc| {np.linalg.norm(mc):.3f}, '
        f't [{tlo:.2f},{thi:.2f}], cond. var {np.round(ws[:4], 3)}')
    # point-mode estimate so far (balance heuristic over N(0,I) and N(mu,I))
    def point_estimate():
        return float(np.sum(allf / mix_ratio(allZ)) / Ntot)
    # y-proposal in the eigen-coordinates of u-perp
    sq = np.clip(ws * 2.0, 0.1, 1.0)
    my = Vs.T @ (mc - (mc @ u) * u)
    my = my * (sq < 0.999)                      # shift only the constrained coordinates
    alpha = 0.3
    if not RARE_IS:                             # plain N(0, I) outer points (weights 1)
        sq = np.ones(d - 1); my = np.zeros(d - 1); alpha = 1.0

    Wrot = np.eye(d - 1)

    def draw(n):
        n0_ = int(round(alpha * n))
        X0 = sobol_normal(max(n0_, 1), d - 1, rng)[:n0_] @ Wrot.T
        X1 = (sobol_normal(n - n0_, d - 1, rng) @ Wrot.T) * np.sqrt(sq)[None, :] + my[None, :]
        X = np.concatenate([X0, X1])
        lq = -0.5 * np.sum((X - my) ** 2 / sq, axis=1) - 0.5 * np.sum(np.log(sq)) + 0.5 * np.sum(X ** 2, axis=1)
        return X, 1.0 / (alpha + (1 - alpha) * np.exp(lq))

    npil = 64
    s0 = ev.used
    Xp, wp = draw(npil)
    mp, _ = rare_line_masses(ev, Xp @ Vs.T, u, thr, tprobe, nbis=12)
    cost = (ev.used - s0) / npil
    vals_p = mp * wp
    mean_l = float(np.mean(vals_p))
    VL = float(np.var(vals_p) / mean_l ** 2) if mean_l > 0 else np.inf
    # point-mode relative variance of the rare indicator under the mixture
    rr = (allf >= thr) / mix_ratio(allZ)
    VP = float(np.var(rr) / max(np.mean(rr), 1e-300) ** 2)
    # relative variance per point under the mean-shift proposal alone (from the cross-entropy batch)
    hq = (fq >= thr) * np.exp(-Zq @ mu + 0.5 * mu @ mu)
    VPq = float(np.var(hq) / np.mean(hq) ** 2) if np.mean(hq) > 0 else np.inf
    if RARE_DECISION == 'aggressive':
        VP = min(VP, VPq)
        use_lines = VL * cost < 8.0 * VP      # lines also gain much more from RQMC (low-dimensional outer integrand)
        if np.mean(mp > 0) > 0.9:
            use_lines = False                 # (nearly) every line hits: half-space-like region, mean-shift IS is near-optimal
    else:
        use_lines = VL * cost < 0.5 * VP
    # re-order the outer coordinates: directions along which the entry/exit points move come first
    T1, T2 = rare_line_masses.last
    Wrot = np.eye(d - 1)
    Sp_std = (Xp - my[None, :]) / np.sqrt(sq)[None, :]      # standardised proposal coordinates of the pilot
    dirs = []
    for T in (T1, T2):
        ok = np.isfinite(T)
        if ok.sum() >= 8:
            A = np.column_stack([np.ones(ok.sum()), Sp_std[ok]])
            lam_r = 1e-3 * ok.sum()
            coef = np.linalg.solve(A.T @ A + lam_r * np.diag([0] + [1] * (d - 1)), A.T @ T[ok])
            b = coef[1:]
            if np.linalg.norm(b) > 0:
                dirs.append(b / np.linalg.norm(b))
    # (the outer ordering stays the conditional-covariance eigen-ordering: regressions on a few dozen pilot lines
    # were found to be too noisy to improve it)
    # chord-midpoint model (exactly affine in y for quadric regions): predicted extra probe per line
    Tm = np.where(np.isfinite(T2), 0.5 * (T1 + T2), T1 + 0.05)
    okm = np.isfinite(Tm)
    mid_coef = None
    if okm.sum() >= 8:
        Am = np.column_stack([np.ones(okm.sum()), Xp[okm]])
        lam_m = 1e-3 * okm.sum()
        mid_coef = np.linalg.solve(Am.T @ Am + lam_m * np.diag([0] + [1] * (d - 1)), Am.T @ Tm[okm])
    if RARE_MODE != 'auto':
        use_lines = RARE_MODE == 'lines'
    log(f'  rare pilot: hit lines {int(np.sum(mp > 0))}/{npil} cost/line {cost:.1f} VL {VL:.3g} VP {VP:.3g} '
        f'-> {"lines" if use_lines else "points"}')
    p0 = max(float(np.mean(hit)), 1e-300)
    VP0 = (1.0 - p0) / p0                      # per-point relative variance of plain N(0, I) sampling
    is_useful = VPq < 0.25 * VP0
    log(f'  rare: per-point relative variance N(0,I) {VP0:.3g}, mean-shift proposal {VPq:.3g} '
        f'-> IS {"useful" if is_useful else "not useful"}')
    if not use_lines and (RARE_POINTS == 'rqmc' or (RARE_POINTS == 'auto' and not is_useful)):
        left = ev.left
        while left >= 64:
            n = 2 ** int(math.floor(math.log2(left)))
            Zn = sobol_normal(n, d, rng) @ basis.T
            fn = ev(Zn)
            allZ = np.concatenate([allZ, Zn]); allf = np.concatenate([allf, fn])
            comps[0] = (np.zeros(d), comps[0][1] + n)
            Ntot = len(allZ)
            left = ev.left
        return point_estimate()
    if not use_lines:
        # point mode: most of the rest from the mean-shift proposal N(m_c, I) (cross-entropy mean), some N(0, I)
        # points for the smooth part; rare part by the balance heuristic over all components
        n_is = int(0.8 * ev.left)
        Zm = sobol_normal(n_is, d, rng)[:n_is] @ basis.T + mc
        fm = ev(Zm)
        comps.append((mc, n_is))
        allZ = np.concatenate([allZ, Zm]); allf = np.concatenate([allf, fm])
        left = ev.left
        if left >= 16:
            Zn = sobol_normal(left, d, rng)[:left] @ basis.T
            fn = ev(Zn)
            allZ = np.concatenate([allZ, Zn]); allf = np.concatenate([allf, fn])
            comps[0] = (np.zeros(d), comps[0][1] + left)
            Zs = np.concatenate([Zs, Zn]); fs = np.concatenate([fs, fn])
        Ntot = len(allZ)
        h_all = allf >= thr
        rare = float(np.sum(c * h_all / mix_ratio(allZ)) / Ntot)
        sm = float(np.mean(fs - c * (fs >= thr)))
        log(f'rare mode (points): smooth {sm:.8g} rare {rare:.8g}; IS hits {int((fm >= thr).sum())}/{n_is}')
        return sm + rare
    rare_mode.debug = {'u': u, 'Vs': Vs, 'Wrot': Wrot}
    n_lines = int(max(16, 0.85 * ev.left / (1.1 * cost)))
    n_lines = 2 ** int(math.floor(math.log2(n_lines))) if n_lines < 1.25 * 2 ** int(math.floor(math.log2(n_lines))) \
        else n_lines
    X, w = draw(n_lines)
    masses = np.zeros(n_lines)
    done = 0
    try:
        for a in range(0, n_lines, 512):
            b = min(n_lines, a + 512)
            tex = None if mid_coef is None else mid_coef[0] + X[a:b] @ mid_coef[1:]
            masses[a:b], _ = rare_line_masses(ev, X[a:b] @ Vs.T, u, thr, tprobe, nbis=12, textra=tex)
            done = b
    except BudgetError:
        log('  rare lines: budget exhausted')
    if done < n_lines:
        rare = float(c * (np.sum(masses[:done] * w[:done]) + np.sum(vals_p)) / (done + npil))
    else:
        rare = float(c * np.mean(masses * w))
    sm = float(np.mean(fs - c * hit))
    left = ev.left
    if left >= 16:
        Xs = sobol_normal(left, d, rng)[:left]
        Zsm = Xs @ basis.T
        vs = ev(Zsm)
        sm2 = float(np.mean(vs - c * (vs >= thr)))
        sm = (sm * len(fs) + sm2 * left) / (len(fs) + left)
        allZ = np.concatenate([allZ, Zsm]); allf = np.concatenate([allf, vs])
        comps[0] = (np.zeros(d), comps[0][1] + left)
        Ntot = len(allZ)
    # guard: the balance-heuristic point estimate of c P(R) is unbiased with a computable standard error; a line
    # estimate far outside its error bar indicates missed parts of R (or similar), and is then not trusted
    rr = c * (allf >= thr) / mix_ratio(allZ)
    rare_pt = float(np.mean(rr)); se_pt = float(np.std(rr) / math.sqrt(len(rr)))
    log(f'rare mode (lines): smooth {sm:.8g} rare {rare:.8g} (c={c:.5g}, lines {done}, '
        f'hit lines {int(np.sum(masses[:done] > 0))}) used {ev.used}; point estimate of the rare part '
        f'{rare_pt:.8g} +- {se_pt:.3g}')
    if abs(rare - rare_pt) > 3.0 * se_pt:
        log('  line estimate inconsistent with the point estimate: point estimate used')
        rare = rare_pt
    return sm + rare


class State:
    def __init__(self):
        self.best = None


def _solve(ev, d, seed, state):
    global GRID
    GRID = None
    t0 = time.time()
    rng = np.random.default_rng([seed, 2024])
    n0 = 1024
    Z0 = sobol_normal(n0, d, rng)
    f0 = ev(Z0)
    state.best = float(np.mean(f0))
    zero_frac = float(np.mean(f0 == 0))
    g1 = (f0[:, None] * Z0).mean(axis=0)
    log(f'd={d} explore: mean={f0.mean():.5g} zero_frac={zero_frac:.3f} |g1|={np.linalg.norm(g1):.3g}')
    # early rare-jump check on the exploration points (saves the gradient and first-batch budget)
    rare0 = detect_rare(f0) if zero_frac < 0.2 and RARE_MODE != 'off' else None
    if rare0 is not None and int(rare0[0].sum()) >= 3:
        hit, thr, J = rare0
        fc = f0 - f0.mean()
        Hs = (Z0 * fc[:, None]).T @ Z0 / n0
        M = Hs @ Hs / max(np.trace(Hs @ Hs), 1e-300) + np.outer(g1, g1) / max(g1 @ g1, 1e-300)
        wm, Vm = np.linalg.eigh(M)
        b0 = Vm[:, np.argsort(wm)[::-1]]
        log(f'rare jump detected in exploration: {hit.sum()} hits, thr {thr:.4g}, jump {J:.4g}')
        try:
            est = rare_mode(ev, d, rng, Z0, f0, thr, J, b0, state)
            state.best = est
            return est, None
        except BudgetError:
            log('rare mode: budget exhausted')
            return state.best, None
    # gradient covariance (GPCA) at exploration points where f is not zero
    ng = int(max(8, min(48, NG_BUDGET // (d + 1))))
    cand = np.where(f0 != 0)[0] if zero_frac > 0.2 else np.arange(n0)
    cand = cand[:ng] if len(cand) >= ng else np.concatenate([cand, np.setdiff1d(np.arange(n0), cand)[:ng - len(cand)]])
    C, G, _ = gradient_cov(ev, d, Z0[cand], h=1e-5, fZ=f0[cand])
    w, Vv = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    basis = Vv[:, order]
    log(f'gpca: ng={ng} top eig frac {np.round(w[order][:5] / max(w.sum(), 1e-300), 4)}')
    rank_c = int(np.sum(w > 1e-10 * max(w.max(), 1e-300)))
    if COMPLETE_BASIS and rank_c < d:
        # fewer gradients than dimensions: the null space of C is ordered by the Stein moments of the exploration
        Vt = basis[:, :rank_c]
        Pc = np.eye(d) - Vt @ Vt.T
        fc0 = f0 - f0.mean()
        H0 = (Z0 * fc0[:, None]).T @ Z0 / n0
        Ms = H0 @ H0 / max(np.trace(H0 @ H0), 1e-300) + np.outer(g1, g1) / max(g1 @ g1, 1e-300)
        wr, Vr = np.linalg.eigh(Pc @ Ms @ Pc)
        Vr = Vr[:, np.argsort(wr)[::-1][:d - rank_c]]
        Q_, _ = np.linalg.qr(np.column_stack([Vt, Vr]))
        Q_[:, :rank_c] = Vt
        basis = Q_
    frac_zero_grad = float(np.mean(np.all(G == 0, axis=1)))
    var_f = float(np.var(f0))
    poincare = var_f / max(float(np.trace(C)), 1e-300)
    jumps = poincare > 1.5
    log(f'Poincare ratio Var f / E|grad f|^2 = {poincare:.3g} -> {"jumps" if jumps else "smooth/kinks"}')
    if jumps and JUMP_BASIS == 'diff':
        # jump-aware difference covariance: D = E[(f(z + h v) - f(z))^2 v v^T], h large enough to straddle jumps
        nv = 1024 if d <= 32 else 1536
        hv = 0.25
        Vr = rng.standard_normal((nv, d))
        Vr /= np.linalg.norm(Vr, axis=1, keepdims=True)
        idx = np.arange(nv) % n0
        fd = ev(Z0[idx] + hv * Vr) - f0[idx]
        Dm = (Vr * (fd ** 2)[:, None]).T @ Vr / nv
        wd, Vd = np.linalg.eigh(Dm)
        sbasis = Vd[:, np.argsort(wd)[::-1]]
        log(f'jump basis: top eig frac {np.round(np.sort(wd)[::-1][:5] / max(wd.sum(), 1e-300), 3)}')
    elif BASIS_MODE == 'stein' and jumps:
        fc = f0 - f0.mean()
        Hs = (Z0 * fc[:, None]).T @ Z0 / n0
        alpha = min(1.0, 1.0 / max(poincare, 1e-12))     # share of the variance a smooth part can carry
        M = alpha * C / max(np.trace(C), 1e-300) + (1 - alpha) * 0.5 * (
            Hs @ Hs / max(np.trace(Hs @ Hs), 1e-300) + np.outer(g1, g1) / max(g1 @ g1, 1e-300))
        wm, Vm = np.linalg.eigh(M)
        sbasis = Vm[:, np.argsort(wm)[::-1]]
    elif KINK_STEIN > 0:
        # smooth / kink case: GPCA basis augmented by the Stein moments (curvature of kink surfaces, mean gradient)
        fc = f0 - f0.mean()
        Hs = (Z0 * fc[:, None]).T @ Z0 / n0
        M = (1 - KINK_STEIN) * C / max(np.trace(C), 1e-300) + KINK_STEIN * 0.5 * (
            Hs @ Hs / max(np.trace(Hs @ Hs), 1e-300) + np.outer(g1, g1) / max(g1 @ g1, 1e-300))
        wm, Vm = np.linalg.eigh(M)
        sbasis = Vm[:, np.argsort(wm)[::-1]]
    else:
        sbasis = basis
    if zero_frac > 0.2 and np.all(f0 >= 0) and frac_zero_grad > 0.5:
        # piecewise-constant payoff (digital type): exact line integrals along the Stein direction
        if True:
            u = g1 / np.linalg.norm(g1)
            P = np.eye(d) - np.outer(u, u)
            # outer ordering: large-step difference covariance (sees the jump boundary), projected on u-perp
            nv = 512
            Vr = rng.standard_normal((nv, d))
            Vr /= np.linalg.norm(Vr, axis=1, keepdims=True)
            idx = np.arange(nv) % n0
            fd = ev(Z0[idx] + 0.25 * Vr) - f0[idx]
            Dm = (Vr * (fd ** 2)[:, None]).T @ Vr / nv
            w2, V2 = np.linalg.eigh(P @ Dm @ P)
            B = V2[:, np.argsort(w2)[::-1][:d - 1]]
            B = B - np.outer(u, u @ B)
            B, _ = np.linalg.qr(B)
            log('direction: Stein (gradients vanish)')
        else:
            u = basis[:, 0]
            B = basis[:, 1:]
        try:
            se0 = float(np.std(f0) / math.sqrt(n0))
            tpos = Z0[f0 != 0] @ u
            glo = max(-T_MAX, float(tpos.min()) - 1.0); ghi = min(T_MAX, float(tpos.max()) + 1.0)
            GRID = np.unique(np.concatenate([np.linspace(-T_MAX, T_MAX, 11), np.arange(glo, ghi, 0.3)]))
            est, vals, ests, wts = preint_support(ev, d, rng, u, B, pos_frac=1.0 - zero_frac,
                                                  ref=(float(np.mean(f0)), se0))
            log(f'preint_support batches={wts} ests={np.round(ests, 6)} used={ev.used} est={est:.10g} '
                f'line std={vals.std():.4g} t={time.time()-t0:.2f}')
            if abs(est - float(np.mean(f0))) > 5.0 * se0 + 1e-12 * abs(est):
                log('final pre-integration estimate inconsistent with the exploration: exploration mean returned')
                state.best = float(np.mean(f0))
                return state.best, None
            state.best = est
            return est, None
        except PreintUnsuitable as exc:
            log(f'pre-integration unsuitable: {exc}; RQMC instead')
    # rare-jump check on a first RQMC batch (in the preliminary basis) when the exploration showed nothing
    basis = sbasis
    nA = 2048 if jumps else 0
    if nA:
        ZA = sobol_normal(nA, d, rng) @ basis.T
        fA = ev(ZA)
        Zs = np.concatenate([Z0, ZA]); fs = np.concatenate([f0, fA])
        rare = detect_rare(fs) if zero_frac < 0.2 and RARE_MODE != 'off' else None
        if rare is not None:
            hit, thr, J = rare
            log(f'rare jump detected: {hit.sum()} hits, thr {thr:.4g}, jump {J:.4g}')
            try:
                est = rare_mode(ev, d, rng, Zs, fs, thr, J, basis, state)
                state.best = est
                return est, None
            except BudgetError:
                log('rare mode: budget exhausted')
                return state.best, None
    # more gradients for the final basis, then one scrambled Sobol' net of 2^13 points
    n_net = 2 ** int(math.floor(math.log2(max(ev.left, 2))))
    if n_net > 8192:
        n_net = 8192
    extra = (ev.left - n_net) // d
    if SMOOTH_MODE == 'seq' and not jumps:
        # one scrambled Sobol' sequence with all the remaining points in the GPCA basis
        n = ev.left
        Xs_ = sobol_normal(n, d, rng)[:n]
        est = float(np.mean(ev(Xs_ @ basis.T)))
        state.best = est
        log(f'rqmc (single sequence of {n}) est={est:.10g}')
        return est, None
    if extra >= 4 and not jumps:
        cand2 = np.setdiff1d(np.arange(n0), cand)
        if zero_frac > 0.2:
            cand2 = cand2[f0[cand2] != 0] if np.sum(f0[cand2] != 0) >= extra else cand2
        cand2 = cand2[:extra]
        C2, G2, _ = gradient_cov(ev, d, Z0[cand2], h=1e-5, fZ=f0[cand2])
        Ct = (C * len(G) + C2 * len(G2)) / (len(G) + len(G2))
        w2, V2 = np.linalg.eigh(Ct)
        basis = V2[:, np.argsort(w2)[::-1]]
        log(f'gpca: {len(G) + len(G2)} gradients, top eig frac {np.round(np.sort(w2)[::-1][:5] / max(w2.sum(), 1e-300), 4)}')
    ests, wts = [], []
    left = ev.left
    while left >= 64:
        n = min(2 ** int(math.floor(math.log2(left))), 8192)
        e_, _ = rqmc_in_basis(ev, basis, n, rng)
        ests.append(e_); wts.append(n)
        left = ev.left
    if jumps:
        # discontinuous integrand: every N(0, I) point is about equally informative -> equal weights per point
        ests += [float(np.mean(fA)), float(np.mean(f0))]
        wts += [nA, n0]
    else:
        wts = [w_ ** 2 for w_ in wts]
    est = float(np.dot(ests, wts) / np.sum(wts))
    state.best = est
    log(f'gpca-rqmc used={ev.used} est={state.best:.10g} t={time.time()-t0:.2f}')
    return state.best, None


def solve(query, d, budget, seed, state=None):
    state = state if state is not None else State()
    ev = Evaluator(query, d, budget)
    try:
        return _solve(ev, d, seed, state)
    except Exception as exc:
        log(f'solver failed ({type(exc).__name__}: {exc}); generic RQMC fallback on {ev.left} points')
        try:
            if ev.left >= 64:
                rng = np.random.default_rng([seed, 77])
                n = ev.left
                est_f = float(np.mean(ev(sobol_normal(n, d, rng)[:n])))
                if state.best is None:
                    state.best = est_f
                else:
                    state.best = 0.5 * (state.best + est_f)
        except Exception as exc2:
            log(f'fallback failed: {exc2}')
        return state.best, None


def main():
    from cubature_protocol import Session
    session = Session()
    state = State()
    try:
        est, bound = solve(session.query, session.d, session.budget, session.seed, state)
    except Exception as exc:  # never fail: fall back to the best estimate available
        log(f'solver failed: {type(exc).__name__}: {exc}')
        est, bound = (state.best if state.best is not None else 0.0), None
    if not math.isfinite(est):
        est = 0.0
    session.result(est)


if __name__ == '__main__':
    main()
