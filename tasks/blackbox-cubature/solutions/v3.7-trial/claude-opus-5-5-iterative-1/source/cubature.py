"""Black-box Gaussian cubature for piecewise smooth integrands (see theory/THEORY.md for the algorithm)."""
import time
import numpy as np
from scipy.special import ndtri, ndtr
from scipy.stats import qmc

from quad import gauss_rule_interval, hermite_rule, phi, normal_mass

TMAX = 7.5
BAND_MAX_MASS = 0.65
GRAD_BUDGET = 1536


class BudgetExhausted(Exception):
    pass


class Oracle:
    def __init__(self, fn, d, budget, deadline):
        self.fn, self.d, self.budget, self.deadline = fn, d, budget, deadline
        self.used = 0

    @property
    def left(self):
        return self.budget - self.used

    def time_left(self):
        return self.deadline - time.monotonic()

    def __call__(self, P):
        P = np.asarray(P, float).reshape(-1, self.d)
        n = len(P)
        if n == 0:
            return np.zeros(0)
        if self.used + n > self.budget:
            raise BudgetExhausted()
        if time.monotonic() > self.deadline + 3.0:
            raise BudgetExhausted()
        P = np.clip(np.nan_to_num(P, nan=0.0, posinf=39.0, neginf=-39.0), -39.9, 39.9)
        v = np.asarray(self.fn(P), float)
        self.used += n
        return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def sobol_uniform(n, dim, rng):
    eng = qmc.Sobol(dim, scramble=True, seed=rng)
    m = int(np.ceil(np.log2(max(n, 2))))
    U = eng.random_base2(m)[:n] if (1 << m) == n else eng.random(n)
    return np.clip(U, 1e-15, 1 - 1e-15)


def sobol_normal(n, dim, rng):
    return ndtri(sobol_uniform(n, dim, rng))


def orth_complement(v, extra=None):
    """Orthonormal basis (d, d-1) of v-perp; columns ordered so that the span of `extra` directions comes first."""
    d = v.size
    cols = [v / np.linalg.norm(v)]
    if extra is not None:
        for e in extra:
            cols.append(e)
    M = np.column_stack(cols + [np.eye(d)])
    Qm, _ = np.linalg.qr(M)
    Qm = Qm[:, :d]
    # first column is +-v
    return Qm[:, 1:]


def fd_gradients(F, X, f0, h=1e-5):
    g, d = X.shape
    P = np.repeat(X, d, axis=0) + h * np.tile(np.eye(d), (g, 1))
    vals = F(P).reshape(g, d)
    return (vals - f0[:, None]) / h


def pca_directions(G):
    """Eigenvectors of sum g g^T (columns, descending)."""
    C = G.T @ G
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]


# ----------------------------------------------------------------------------------------------
# plain (rotated) RQMC
# ----------------------------------------------------------------------------------------------
class LineEngine:
    """Evaluates f along lines y + t v and refines (zero, positive) brackets by bisection."""

    def __init__(self, F, v, d):
        self.F, self.v, self.d = F, v, d

    def evalt(self, Y, T):
        n, m = T.shape
        P = (Y[:, None, :] + T[:, :, None] * self.v[None, None, :]).reshape(-1, self.d)
        return self.F(P).reshape(n, m)

    def bisect(self, Y, br, nb_max=24, tol=2e-7, kink_rel=1e-3, scale=1.0):
        """Shrink the brackets. A bracket whose positive-side value is tiny relative to `scale` after it is
        narrower than 1e-3 is treated as a kink (location error enters quadratically) and stops early."""
        lo_a, lo_b, hi_a, hi_b = br['lo_a'].copy(), br['lo_b'].copy(), br['hi_a'].copy(), br['hi_b'].copy()
        need_lo, need_hi = br['need_lo'].copy(), br['need_hi'].copy()
        f_lo, f_hi = br['f_lo'].copy(), br['f_hi'].copy()
        for _ in range(nb_max):
            need_lo &= (lo_b - lo_a > tol) & ~((lo_b - lo_a < 1e-3) & (f_lo < kink_rel * scale))
            need_hi &= (hi_b - hi_a > tol) & ~((hi_b - hi_a < 1e-3) & (f_hi < kink_rel * scale))
            il = np.where(need_lo)[0]; ih = np.where(need_hi)[0]
            if il.size + ih.size == 0 or self.F.left < il.size + ih.size:
                break
            ml = 0.5 * (lo_a[il] + lo_b[il]); mh = 0.5 * (hi_a[ih] + hi_b[ih])
            Pq = np.vstack([Y[il] + ml[:, None] * self.v[None, :], Y[ih] + mh[:, None] * self.v[None, :]])
            fv = self.F(Pq)
            fl, fh = fv[:il.size], fv[il.size:]
            pl = fl > 0; ph = fh > 0
            lo_b[il] = np.where(pl, ml, lo_b[il]); lo_a[il] = np.where(pl, lo_a[il], ml)
            f_lo[il] = np.where(pl, fl, f_lo[il])
            hi_a[ih] = np.where(ph, mh, hi_a[ih]); hi_b[ih] = np.where(ph, hi_b[ih], mh)
            f_hi[ih] = np.where(ph, fh, f_hi[ih])
        lo = np.where(br['need_lo'], 0.5 * (lo_a + lo_b), -TMAX)
        hi = np.where(br['need_hi'], 0.5 * (hi_a + hi_b), TMAX)
        return lo, hi, br['anyp']


def solve(fn, d, budget, seed, time_limit=30.0, t0=None, log=None):
    t0 = time.monotonic() if t0 is None else t0
    deadline = t0 + time_limit - 6.0
    F = Oracle(fn, d, budget, deadline)
    rng = np.random.default_rng(seed)
    state = {'est': None}
    try:
        return _solve(F, d, rng, state, log)
    except Exception as exc:  # pragma: no cover - safety net
        if log:
            log(f'error {type(exc).__name__}: {exc}')
        est = state.get('est')
        good = est is not None and np.isfinite(est)
        if good and F.used >= 6144:
            return est
        # early failure: plain scrambled-Sobol' RQMC with what is left
        try:
            n = min(F.left, 8192)
            if n >= 256 and F.time_left() > 2.0:
                Z = sobol_normal(n, d, np.random.default_rng([rng.integers(1 << 31), 7]))
                return float(F(Z).mean())
        except Exception:
            pass
        return est if good else 0.0


def _solve(F, d, rng, state, log):
    # gradient sample at random points; its base values double as a small exploration sample
    ng = int(np.clip(GRAD_BUDGET // (d + 1), 16, 64))
    Zg = rng.standard_normal((ng, d))
    vg = F(Zg)
    state['est'] = float(vg.mean())
    zf = float(np.mean(vg == 0.0))
    if zf > 0.2:
        # zero-heavy integrand (option payoffs): gradients only carry information where f != 0
        Ze = rng.standard_normal((512, d))
        ve = F(Ze)
        Zall, vall = np.vstack([Zg, Ze]), np.concatenate([vg, ve])
        nz = np.where(vall != 0.0)[0]
        if nz.size >= 4:
            sel = nz[:ng]
            Zg, vg = Zall[sel], vall[sel]
        state['explore'] = (Zall, vall)
    return solve_generic(F, d, rng, Zg, vg, state, log)


def detect_rare(v):
    """Detect a rare jump: a small cluster of values separated from the bulk by a huge gap, with a nearly
    constant level (a plateau). Heavy but continuous tails (e.g. exponential growth) are rejected.
    Returns (thr, J0, sign) or None."""
    v = np.asarray(v, float)
    med = float(np.median(v))
    q10, q90 = np.quantile(v, [0.1, 0.9])
    s = max(float(q90 - q10), 1e-9 * max(1.0, abs(med)))
    for sign in (1.0, -1.0):
        dev = sign * (v - med)
        hits = dev > 50.0 * s + 1e-9
        nh = int(hits.sum())
        if nh < 1 or hits.mean() > 0.05:
            continue
        level = float(np.median(dev[hits]))
        gap = float(dev[hits].min() - dev[~hits].max())
        spread = float(dev[hits].max() - dev[hits].min())
        if gap < 0.5 * level or spread > 0.2 * level:
            continue
        J0 = sign * level
        return med + 0.5 * J0, J0, sign
    return None


def inside_fn(rare):
    thr, J0, sign = rare
    return lambda vals: sign * (vals - thr) > 0


def gauss_logpdf(Z):
    return -0.5 * np.sum(Z * Z, axis=1) - 0.5 * Z.shape[1] * np.log(2 * np.pi)


def ce_fit(F, d, rng, H, inside, n_iter, n_pilot, log=None, c0=0.0):
    """Cross-entropy fit of a Gaussian proposal to the interior of R. Returns (c, S, stage list, samples)."""
    c = H.mean(axis=0)
    nh = len(H)
    S = np.cov(H.T) if nh > 2 else np.eye(d) * 0.3

    def regularise(S, nh):
        lam = nh / (nh + 1.0 * d)
        S = lam * S + (1 - lam) * np.eye(d) * min(1.0, max(np.trace(S) / d, 0.05))
        w, V = np.linalg.eigh(0.5 * (S + S.T))
        w = np.clip(w * 1.25, 0.004, 1.6)
        return (V * w) @ V.T

    S = regularise(S, nh)
    stages, samples = [], []
    for it in range(n_iter):
        Z, ins, w, vals = _is_stage(F, d, rng, c, S, n_pilot, inside, return_vals=True)
        if w.sum() <= 0:
            continue
        gfv = w * (vals - c0)
        stages.append((w.mean(), max(w.var(), 1e-300) / len(w), float(gfv.mean()), max(float(gfv.var()), 1e-300) / len(w)))
        samples.append((Z, ins, w))
        wn = w / w.sum()
        c_new = wn @ Z
        D = Z - c_new
        S_new = (D * wn[:, None]).T @ D
        ess = w.sum() ** 2 / max((w * w).sum(), 1e-300)
        c, S = c_new, regularise(S_new, ess)
        if log:
            log(f'  CE it{it}: hits={ins.sum()} ess={ess:.1f} P~{w.mean():.4e}')
        stages[-1] = stages[-1] + (ess,)
    return c, S, stages, samples


def _is_stage(F, d, rng, c, S, n, inside, return_vals=False):
    L = np.linalg.cholesky(S)
    X = sobol_normal(n, d, rng)
    Z = c + X @ L.T
    vals = F(Z)
    ins = inside(vals)
    logw = gauss_logpdf(Z) - (gauss_logpdf(X) - np.sum(np.log(np.diag(L))))
    w = np.exp(logw) * ins
    if return_vals:
        return Z, ins, w, vals
    return Z, ins, w


def constrained_subspace(Z, ins, c):
    """Generalised eigen-analysis of Cov(inside) against Cov(all) for proposal samples Z with labels ins.
    Directions in which membership of R does not depend on the coordinate have ratio ~1; constrained
    directions have ratio < 1. Returns (ratios ascending, vectors)."""
    D = Z - c
    Sa = D.T @ D / len(D)
    Di = D[ins]
    Si = Di.T @ Di / max(len(Di), 1)
    wa, Va = np.linalg.eigh(0.5 * (Sa + Sa.T))
    wa = np.maximum(wa, 1e-12)
    W = Va / np.sqrt(wa)
    M = W.T @ Si @ W
    lam, U = np.linalg.eigh(0.5 * (M + M.T))
    vecs = W @ U
    vecs /= np.linalg.norm(vecs, axis=0, keepdims=True)
    return lam, vecs


def _line_runs_mass(F, eng, Y, grid, inside, nb, c0=None, m_nodes=5):
    """For each line y + t u, locate the runs of R on the grid, refine their edges by bisection and return
    the normal mass of the runs (runs touching a grid end are treated as open to that side)."""
    nl, g = len(Y), grid.size
    Tg = np.broadcast_to(grid, (nl, g)).copy()
    ins = inside(eng.evalt(Y, Tg))
    res = np.zeros(nl)
    tr = np.diff(ins.astype(int), axis=1)
    jobs = []
    for i in np.where(ins.any(axis=1))[0]:
        if ins[i, 0]:
            jobs.append((i, -TMAX, grid[0], 2))
        for j in np.where(tr[i] == 1)[0]:
            jobs.append((i, grid[j], grid[j + 1], 0))
        for j in np.where(tr[i] == -1)[0]:
            jobs.append((i, grid[j + 1], grid[j], 1))
        if ins[i, -1]:
            jobs.append((i, TMAX, grid[-1], 3))
    if not jobs:
        return res, np.zeros(nl)
    J = np.array(jobs, dtype=float)
    li = J[:, 0].astype(int); a = J[:, 1].copy(); b = J[:, 2].copy(); kind = J[:, 3].astype(int)
    act = kind <= 1
    u = eng.v
    for _ in range(nb):
        ia = np.where(act)[0]
        if ia.size == 0 or F.left < ia.size:
            break
        mid = 0.5 * (a[ia] + b[ia])
        fin = inside(F(Y[li[ia]] + mid[:, None] * u[None, :]))
        b[ia] = np.where(fin, mid, b[ia]); a[ia] = np.where(fin, a[ia], mid)
    edge = np.where(act, 0.5 * (a + b), a)
    run_line, run_s, run_e = [], [], []
    for i in np.unique(li):
        sel = li == i
        e = edge[sel]; k = kind[sel]
        o = np.argsort(e); e = e[o]; k = k[o]
        starts = e[(k == 0) | (k == 2)]; ends = e[(k == 1) | (k == 3)]
        m = min(len(starts), len(ends))
        for r in range(m):
            run_line.append(i); run_s.append(starts[r]); run_e.append(ends[r])
    resf = np.zeros(nl)
    eng.last_run_lengths = np.array(run_e) - np.array(run_s) if run_line else np.zeros(0)
    if run_line:
        rl = np.array(run_line); rs = np.array(run_s); re_ = np.array(run_e)
        np.add.at(res, rl, normal_mass(rs, re_))
        if c0 is not None and F.left >= m_nodes * len(rl):
            T, W = gauss_rule_interval(rs, re_, m_nodes, tmax=TMAX)
            fv = eng.evalt(Y[rl], T)
            np.add.at(resf, rl, (W * (fv - c0)).sum(axis=1))
    return res, resf


def rare_lines_probability(F, d, rng, inside, u1, B, tlo, thi, mu=None, Sig=None, log=None, c0=0.0):
    """Preintegration along u1: lines y + t u1, y = B x, x ~ N(0, I_{d-1}) by RQMC. Returns
    (P(R), E[(f - c0) 1_R]).  Batch 1 (128 lines) is followed by a batch using the rest of the budget in a
    basis reordered by the directions in which the line values vary (weighted first and second
    Stein moments of batch 1) and a grid adapted to the observed run lengths; batches are combined with
    weights ~ n^2."""
    tlo, thi = max(tlo, -TMAX + 0.1), min(thi, TMAX - 0.1)
    eng = LineEngine(F, u1, d)
    nb = 16
    m = d - 1
    batches = []
    nl = 128
    spacing = 0.12
    for bi in range(2):
        if nl < 16:
            break
        g = int(np.clip(np.ceil((thi - tlo) / spacing), 8, 24))
        grid = np.linspace(tlo, thi, g)
        used0 = F.used
        X = sobol_normal(nl, m, rng)
        res, resf = _line_runs_mass(F, eng, X @ B.T, grid, inside, nb, c0=c0)
        batches.append((nl, float(np.mean(res)), float(np.mean(res > 0)), float(np.mean(resf)), g))
        if bi == 0 and np.mean(res > 0) < 0.1:
            if log:
                log(f'  lines: batch-1 hit fraction {np.mean(res > 0):.2f} too small; abandoning lines')
            return None, None
        cost = (F.used - used0) / nl
        if bi == 0 and res.sum() > 0:
            rl = eng.last_run_lengths
            if rl.size:
                spacing = float(np.clip(0.5 * np.quantile(rl, 0.05), 0.12, 0.5))
            g2 = int(np.clip(np.ceil((thi - tlo) / spacing), 8, 24))
            cost = cost - g + g2
        nl = 1 << int(np.floor(np.log2(max(F.left / max(cost * 1.15, 1.0), 1))))
    ns = np.array([b[0] for b in batches], float); es = np.array([b[1] for b in batches])
    efs = np.array([b[3] for b in batches])
    ww = ns ** 2 / np.sum(ns ** 2)
    P = float(np.dot(ww, es)); IR = float(np.dot(ww, efs))
    if log:
        log(f'  lines: [{tlo:.2f},{thi:.2f}] batches={[(b[0], round(b[2], 2), b[4]) for b in batches]} '
            f'est={np.round(es / max(P, 1e-300), 4)} P={P:.6e} E[(f-c0)1R]={IR:.6e} used={F.used}')
    return P, IR


def robust_gradients(F, Z, v):
    G = fd_gradients(F, Z, v)
    nrm = np.linalg.norm(G, axis=1)
    med = np.median(nrm[nrm > 0]) if np.any(nrm > 0) else 0.0
    keep = (nrm <= 2000.0 * med + 1e-300) & np.isfinite(nrm)
    return G[keep] if keep.sum() >= 2 else G


def solve_generic(F, d, rng, Z0, v0, state, log):
    G = robust_gradients(F, Z0, v0)
    w, V = pca_directions(G)
    # main net: 4096 points first, extended to 8192 from the same scrambled sequence when no rare jump shows
    eng = qmc.Sobol(d, scramble=True, seed=rng)
    U1 = np.clip(eng.random_base2(12), 1e-15, 1 - 1e-15)
    Z1 = ndtri(U1) @ V.T
    v1 = F(Z1)
    state['est'] = float(v1.mean())
    rare = detect_rare(np.concatenate([v0, v1]))
    if rare is None and np.mean(v1 == 0.0) > 0.25 and np.any(v1 != 0.0):
        est = band_conditioned(F, d, rng, V, G, Z1, v1, state, log)
        if est is not None:
            return est
    if rare is None and not np.any(np.linalg.norm(G, axis=1) > 0):
        # jump-only integrand (vanishing gradients): first axis along the Stein direction E[(f - mean f) Z]
        s = (v1 - v1.mean()) @ Z1
        if np.linalg.norm(s) > 0:
            V = orth_complement(s / np.linalg.norm(s))
            V = np.column_stack([s / np.linalg.norm(s), V])
            tot1, n1 = float(v1.sum()), len(v1)
            eng2 = qmc.Sobol(d, scramble=True, seed=rng)
            tot2, n2 = 0.0, 0
            while F.left > 0 and F.time_left() > 3.0:
                k = min(F.left, 4096)
                U = np.clip(eng2.random(k), 1e-15, 1 - 1e-15)
                tot2 += float(F(ndtri(U) @ V.T).sum()); n2 += k
                state['est'] = (tot1 + tot2) / (n1 + n2)
            est = (tot1 + tot2) / (n1 + n2)
            if log:
                log(f'stein-basis: n1={n1} n2={n2} est={est:.8f} (block1 {tot1 / n1:.8f}, rest {tot2 / max(n2, 1):.8f})')
            return est
    if rare is None and F.left >= 4096 + 256:
        U2 = np.clip(eng.random(4096), 1e-15, 1 - 1e-15)
        Z2 = ndtri(U2) @ V.T
        v2 = F(Z2)
        Zm, vm = np.vstack([Z1, Z2]), np.concatenate([v1, v2])
        state['est'] = float(vm.mean())
        rare = detect_rare(np.concatenate([v0, vm]))
    else:
        Zm, vm = Z1, v1
    n_main = len(vm)
    Zs = [Zm]
    if rare is None:
        # continue the same scrambled sequence: the estimate is the mean over its first N points
        tot, n = float(vm.sum()), n_main
        while F.left > 0 and F.time_left() > 3.0:
            m = min(F.left, 4096)
            U3 = np.clip(eng.random(m), 1e-15, 1 - 1e-15)
            tot += float(F(ndtri(U3) @ V.T).sum()); n += m
            state['est'] = tot / n
        est = tot / n
        state['est'] = est
        if log:
            log(f'generic: ng={len(G)} n={n} est={est:.8f} top eig={np.round(w[:4] / max(w.sum(), 1e-300), 3)}')
        return est
    # rare-jump decomposition: I = E[f - J0 1_R] + J0 P(R)
    thr, J0, sign = rare
    inside = inside_fn(rare)
    ins_m = inside(vm)
    T1 = float(np.mean(vm - J0 * ins_m))
    H = np.vstack([Z0[inside(v0)], Zs[0][ins_m]])
    if log:
        log(f'rare: J0={J0:.3f} thr={thr:.3f} hits explo={inside(v0).sum()} main={ins_m.sum()} T1={T1:.6f} naiveP={ins_m.mean():.4e}')
    state['est'] = T1 + J0 * float(ins_m.mean())
    # c0: level of f just outside R (median of values), A = E[f 1_{R^c} + c0 1_R] by RQMC
    c0 = float(np.median(vm[~ins_m])) if (~ins_m).any() else 0.0
    A = float(np.mean(np.where(ins_m, c0, vm)))
    Bv = rare_region_integral(F, d, rng, H, inside, c0, log, main=(Zm, vm, ins_m))
    if Bv is None:
        # region estimate unreliable: plain continuation of the main scrambled sequence (unbiased)
        tot, n = float(vm.sum()), len(vm)
        while F.left > 0 and F.time_left() > 3.0:
            m = min(F.left, 4096)
            U3 = np.clip(eng.random(m), 1e-15, 1 - 1e-15)
            tot += float(F(ndtri(U3) @ V.T).sum()); n += m
        est = tot / n
        state['est'] = est
        if log:
            log(f'rare: fallback to plain RQMC, n={n} est={est:.8f}')
        return est
    est = A + Bv
    state['est'] = est
    if log:
        log(f'rare: c0={c0:.4f} A={A:.6f} B={Bv:.6f} est={est:.8f} (naive {vm.mean():.8f})')
    return est


def band_conditioned(F, d, rng, V, G, Z1, v1, state, log):
    """Zero-heavy integrands: f vanishes outside a band {lo < z.v < hi} along the dominant direction v.
    The remaining budget samples t = z.v from the normal law restricted to the band (exact inversion) and
    the orthogonal part by RQMC in the gradient basis; f outside the band is checked on the first block."""
    nzm = v1 != 0.0
    gn = np.linalg.norm(G, axis=1)
    if np.mean(gn > 0) > 0.5:
        Gn = G[gn > 0] / gn[gn > 0, None]
        _, Vg = pca_directions(Gn)
        v = Vg[:, 0]
    else:
        s = (v1 - v1.mean()) @ Z1
        if np.linalg.norm(s) == 0:
            return None
        v = s / np.linalg.norm(s)
    t1 = Z1 @ v
    tp = t1[nzm]
    if np.mean(tp) < 0:
        v, t1, tp = -v, -t1, -tp
    span = float(tp.max() - tp.min())
    m = 0.3 + 0.15 * span
    lo = float(tp.min() - m); hi = float(tp.max() + m)
    lo = -TMAX if tp.min() < -2.5 else lo
    hi = TMAX if tp.max() > 2.5 else hi
    mass = float(normal_mass(lo, hi))
    if mass > BAND_MAX_MASS or F.left < 1024:
        return None
    outside = (t1 < lo) | (t1 > hi)
    I_out = float(np.mean(v1 * outside))
    B = orth_complement(v, [V[:, j] for j in range(min(d - 1, 24))])
    eng = qmc.Sobol(d, scramble=True, seed=rng)
    tot, n = 0.0, 0
    a_lo, a_hi = ndtr(lo), ndtr(hi)
    upper = lo > 0
    while F.left > 0 and F.time_left() > 3.0:
        k = min(F.left, 4096)
        U = np.clip(eng.random(k), 1e-15, 1 - 1e-15)
        if upper:
            q = ndtr(-hi) + (1 - U[:, 0]) * mass
            t = -ndtri(np.clip(q, 1e-300, 1 - 1e-16))
        else:
            q = a_lo + U[:, 0] * mass
            t = ndtri(np.clip(q, 1e-300, 1 - 1e-16))
        t = np.clip(t, lo, hi)
        Z = ndtri(U[:, 1:]) @ B.T + t[:, None] * v[None, :]
        tot += float(F(Z).sum()); n += k
        state['est'] = mass * tot / n + I_out
    est = mass * tot / n + I_out
    if log:
        log(f'band: v-band=[{lo:.3f},{hi:.3f}] mass={mass:.4f} n={n} I_out={I_out:.3e} est={est:.8f} (block1 {v1.mean():.8f})')
    return est


def rare_region_integral(F, d, rng, H, inside, c0, log=None, main=None):
    """E[(f - c0) 1_R] for the rare region R: preintegration along lines when R is constrained in a few
    directions only, otherwise cross-entropy importance sampling. The proposal is seeded by pCN samples."""
    n_pilot = 1024 if F.left > 6000 else 512
    c, S, stages, samples = ce_fit(F, d, rng, H, inside, 1, n_pilot, log, c0=c0)
    if not samples:
        return None
    pilot_ess = stages[-1][4] if len(stages[-1]) > 4 else 0.0
    Zq, insq, wq = samples[-1]
    lam, vecs = constrained_subspace(Zq, insq, Zq[insq].mean(axis=0))
    lam6 = np.maximum(lam[:min(5, d)], 1e-6)
    gaps = lam6[1:] / lam6[:-1]
    j = int(np.argmax(gaps))
    if j == 0:
        k_cons = 1 if (gaps[0] > 2.5 and lam6[0] < 0.3) else 0
    else:
        k_cons = j + 1 if (gaps[j] > 1.6 and lam6[j] < 0.5 and j + 1 <= 3) else 0
    if log:
        log(f'  SAVE ratios: {np.round(lam[:6], 3)} ... k_cons={k_cons}')
    if 1 <= k_cons <= 4 and insq.sum() >= max(60, 5 * d):
        Ucols = vecs[:, :k_cons]
        Uo, _ = np.linalg.qr(Ucols)
        cU = Uo @ (Uo.T @ c)
        if np.linalg.norm(cU) > 1.5:
            u1 = cU / np.linalg.norm(cU)
        else:
            u1 = Uo[:, 0]
        others = [vecs[:, j] - (vecs[:, j] @ u1) * u1 for j in range(min(d, k_cons + 3))]
        others = [o / np.linalg.norm(o) for o in others if np.linalg.norm(o) > 1e-6]
        B = orth_complement(u1, others)
        tp = Zq[insq] @ u1
        # outer importance proposal fitted to the y-marginal of phi restricted to R
        ko = min(len(others), d - 1, 3)
        Xin = ((Zq[insq] - np.outer(tp, u1)) @ B)[:, :ko]
        wi = wq[insq]
        mu, Sig = None, None
        if wi.sum() > 0 and ko >= 1:
            wn = wi / wi.sum()
            ess = 1.0 / np.sum(wn ** 2)
            mu_k = wn @ Xin
            D = Xin - mu_k
            Sg = (D * wn[:, None]).T @ D
            lamr = ess / (ess + 4.0 * ko)
            Sg = lamr * Sg + (1 - lamr) * np.eye(ko)
            ws_, Vs_ = np.linalg.eigh(0.5 * (Sg + Sg.T))
            Sig = np.eye(d - 1)
            mu = np.zeros(d - 1)
            mu[:ko] = mu_k * lamr
        P, IR = rare_lines_probability(F, d, rng, inside, u1, B, tp.min() - 0.6, tp.max() + 0.6, None, None, log, c0=c0)
        if IR is not None:
            return IR
    if pilot_ess < max(10.0, 0.5 * d):
        # full-covariance proposal unreliable: try a one-dimensional drift along the Fisher (LDA) direction
        # separating inside/outside pilot samples; weights then depend on w.z only.
        if log:
            log(f'  pilot ESS {pilot_ess:.1f} too small: no region estimate')
        return None
    # importance sampling: deterministic mixture of the main RQMC sample (law phi) and points from the
    # fitted proposal q; balance-heuristic weights phi / (a phi + (1-a) q) are bounded by 1/a, so the
    # estimator is never much worse than the plain RQMC estimate of E[(f - c0) 1_R].
    Zm, vm, ins_m = main
    n_q = min(F.left, 1 << int(np.floor(np.log2(max(F.left, 64)))))
    if n_q < 64:
        return float(np.mean((vm - c0) * ins_m))
    L = np.linalg.cholesky(S)
    ld = float(np.sum(np.log(np.diag(L))))
    X = sobol_normal(n_q, d, rng)
    Zq2 = c + X @ L.T
    vq2 = F(Zq2)
    insq2 = inside(vq2)
    a = len(vm) / (len(vm) + n_q)

    def logq(Z):
        Xs = np.linalg.solve(L, (Z - c).T).T
        return -0.5 * np.sum(Xs * Xs, axis=1) - ld - 0.5 * d * np.log(2 * np.pi)

    def wts(Z):
        lp = gauss_logpdf(Z)
        return np.exp(lp - np.logaddexp(np.log(a) + lp, np.log(1 - a) + logq(Z)))

    g_main = wts(Zm[ins_m]) * (vm[ins_m] - c0)
    g_q = wts(Zq2[insq2]) * (vq2[insq2] - c0)
    IR = float((g_main.sum() + g_q.sum()) / (len(vm) + n_q))
    wq_ = wts(Zq2[insq2])
    ess = wq_.sum() ** 2 / max((wq_ ** 2).sum(), 1e-300) if wq_.size else 0.0
    naive = float(np.mean((vm - c0) * ins_m))
    if log:
        log(f'  mixture IS: a={a:.2f} n_q={n_q} hits_q={insq2.sum()} ess_q={ess:.1f} E[(f-c0)1R]={IR:.6e} '
            f'(naive {naive:.6e})')
    if ess < max(30.0, d):
        # heavy-tailed weights: the IS estimate is unreliable (typically biased low in practice); use the
        # unbiased estimate from the main sample instead
        return naive
    return IR

