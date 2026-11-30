"""Per-family human baselines of blackbox-cubature v3.8 (analysis/FAMILY_BASELINES.md): one program with one method per
family, each a black-box implementation of a published method that counts every query against the budget. Every
randomized point set is a scrambled Sobol' net of power-of-two size.

  gpca     GPCA-RQMC (Xiao and Wang 2019), the r2 reference: forward-difference gradients at a pilot net give the
           eigenbasis of E[grad f grad f^T]; one net in that basis, leading eigenvector first.
  preint   preintegration along the active-subspace direction (Liu and Owen 2023): the direction is the leading
           eigenvector of the gradient covariance plus the outer product of the Stein vector E[(f(Z) - mean) Z] (which
           also sees jumps); the lines sit at net points of the complement in GPCA order. Line integrals over the normal
           law: adaptive Simpson in the normal-quantile variable (refinement localizes kinks, ridges and jumps).
  preint0  the same with numerical smoothing for payoffs that vanish on one side (Bayer, Ben Hammouda, Tempone 2023):
           Gauss-Hermite probes, the zero/non-zero boundary bracketed and refined by bisection and secant steps, each
           non-zero piece by the Gauss rule of the normal law restricted to it.
  tailpre  preintegration for a rare jump along an unknown direction: a pilot at inflated scales finds the rare set,
           the direction is the weighted mean of the hits; on every line the jump is bracketed between Gauss-Hermite
           probes (plus far-tail probes), located by bisection on the value gap, and both sides are integrated by the
           restricted Gauss rules.
  ds       directional simulation (Deak 1980; Bjerager 1988): Z = R U with U uniform on the sphere and R ~ chi_d
           independent; directions from normalized net points in antithetic pairs; radial integrals by adaptive Simpson
           in the chi_d quantile variable (any number of boundary crossings).
  ceis     cross-entropy importance sampling (Rubinstein 1999; Rubinstein and Kroese 2004) for rare sets: a pilot at
           several scales finds the spike; Gaussian proposals are refitted on their own draws (likelihood-ratio
           weights), keeping only covariance directions and mean components that the hits determine significantly
           (the rest stay standard normal); the main phase samples a defensive mixture with the standard normal
           (balance-heuristic weights, Veach and Guibas 1995; Owen and Zhou 2000), so the estimator stays unbiased.
           Without a spike it falls back to gpca on the remaining budget.

Which method runs: method.txt next to this script (candidate measurements), else the family named in the init message
(sent only to the reference run by the grading driver), else gpca.
"""
import math
import warnings
from pathlib import Path

import numpy as np
from scipy import special, stats

from cubature_protocol import Session

SQRT2PI = math.sqrt(2.0 * math.pi)
FD_STEP = 0.05
PILOT_FRACTION = 1 / 8
PILOT_GRADIENTS = 64
SIMPSON_MIN = 25        # adaptive Simpson: 9 starting nodes, then refinements of 2 nodes
EDGE = 1e-12            # quantile variable kept in [EDGE, 1 - EDGE]
PROBES = 8              # Gauss-Hermite probes per line (preint0, tailpre)
TAIL_PROBES = (5.0, 6.0)
BISECT = 14
PIECE_NODES = 6
U_MAX = 8.5
CE_SCALES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
CE_STAGE = 2048
CE_MAIN = (2048, 8192)  # main phase: standard-normal and proposal draws
SPIKE = 20.0            # a hit exceeds the median by SPIKE median absolute deviations
# the per-family choice (analysis/FAMILY_BASELINES.md section 5): a candidate replaces gpca only with a mean paired gain
# of at least 0.1 over gpca on the samples and feedback instances (6 seeds) and a positive gain on most of them
FAMILY_METHOD = {'H3t': 'rareis', 'C1t': 'rareis', 'C5': 'rareis', 'lv_digital': 'tailpre2'}


def sobol_normal(d: int, n: int, seed: int) -> np.ndarray:
    sampler = stats.qmc.Sobol(d, scramble=True, rng=np.random.default_rng(seed))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        u = sampler.random(n)
    return special.ndtri(np.clip(u, 1e-16, 1 - 1e-16))


def pow2(n: int) -> int:
    return 1 << (int(max(n, 1)).bit_length() - 1)


def gradients(session: Session, n: int, seed: int):
    """Forward-difference gradients at n scrambled Sobol' points, with the values and the points."""
    d = session.d
    z = sobol_normal(d, n, seed)
    vals = session.query(np.concatenate([z] + [z + FD_STEP * e for e in np.eye(d)])).reshape(d + 1, n)
    return (vals[1:] - vals[0]).T / FD_STEP, vals[0], z


def eigenbasis(grads: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    c = grads.T @ grads / len(grads)
    if extra is not None:
        c = c + np.outer(extra, extra)
    eig, vec = np.linalg.eigh(c)
    return vec[:, np.argsort(eig)[::-1]]


def complete(theta: np.ndarray, grads: np.ndarray) -> np.ndarray:
    """Orthonormal basis with theta first and the rest in GPCA order of the gradients projected off theta."""
    theta = theta / np.linalg.norm(theta)
    p = np.eye(len(theta)) - np.outer(theta, theta)
    c = p @ (grads.T @ grads / max(len(grads), 1)) @ p - np.outer(theta, theta)
    eig, vec = np.linalg.eigh(c)
    return np.column_stack([theta, vec[:, np.argsort(eig)[::-1][:-1]]])


def pilot_size(session: Session) -> int:
    return max(1, min(PILOT_GRADIENTS, int(session.budget * PILOT_FRACTION) // (session.d + 1)))


# ---------------------------------------------------------------- GPCA-RQMC

def gpca(session: Session) -> float:
    d, seed = session.d, session.seed
    grads = gradients(session, max(1, min(PILOT_GRADIENTS, int(session.remaining * PILOT_FRACTION) // (d + 1))),
                      seed + 1)[0]
    main = pow2(session.remaining)
    extra = (session.remaining - main) // (d + 1)
    if extra:
        grads = np.vstack([grads, gradients(session, extra, seed + 2)[0]])
    return float(session.query(sobol_normal(d, main, seed) @ eigenbasis(grads).T).mean())


# ---------------------------------------------------------------- line integrals

def simpson_lines(session: Session, origins: np.ndarray, dirs: np.ndarray, quantile, per_line: int) -> np.ndarray:
    """For every row i, the integral over s in (0, 1) of f(origins[i] + quantile(s) dirs[i]) ds: the expectation of f
    along the line under the law with that quantile function. Adaptive Simpson: nine nodes in four panels, then rounds
    that split, on every line, the panel with the largest gap between its Simpson and trapezoid values (two new nodes
    per line and round)."""
    n = len(origins)
    rounds = max(0, (per_line - 9) // 2)
    cap = 4 + rounds
    s0 = np.clip(np.linspace(0.0, 1.0, 9), EDGE, 1.0 - EDGE)

    def evaluate(s):
        pts = origins[:, None, :] + quantile(s)[:, :, None] * dirs[:, None, :]
        return session.query(pts.reshape(-1, origins.shape[1])).reshape(s.shape)

    v0 = evaluate(np.broadcast_to(s0, (n, 9)).copy())
    a = np.full((n, cap), np.nan)
    m, b, fa, fm, fb = a.copy(), a.copy(), a.copy(), a.copy(), a.copy()
    for j in range(4):
        a[:, j], m[:, j], b[:, j] = s0[2 * j], s0[2 * j + 1], s0[2 * j + 2]
        fa[:, j], fm[:, j], fb[:, j] = v0[:, 2 * j], v0[:, 2 * j + 1], v0[:, 2 * j + 2]
    used, rows = 4, np.arange(n)
    for _ in range(rounds):
        width = b[:, :used] - a[:, :used]
        gap = width / 6.0 * (4.0 * fm[:, :used] - 2.0 * fa[:, :used] - 2.0 * fb[:, :used])
        j = np.argmax(np.abs(gap), axis=1)
        aj, mj, bj, faj, fmj, fbj = a[rows, j], m[rows, j], b[rows, j], fa[rows, j], fm[rows, j], fb[rows, j]
        q = np.stack([(aj + mj) / 2.0, (mj + bj) / 2.0], axis=1)
        fq = evaluate(q)
        m[rows, j], b[rows, j], fm[rows, j], fb[rows, j] = q[:, 0], mj, fq[:, 0], fmj
        a[:, used], m[:, used], b[:, used], fa[:, used], fm[:, used], fb[:, used] = mj, q[:, 1], bj, fmj, fq[:, 1], fbj
        used += 1
    width = b[:, :used] - a[:, :used]
    return (width / 6.0 * (fa[:, :used] + 4.0 * fm[:, :used] + fb[:, :used])).sum(axis=1)


def truncated_gauss(a: np.ndarray, b: np.ndarray, n: int = PIECE_NODES, m: int = 64):
    """n-point Gauss rules of the normal density restricted to [a_s, b_s], one per row: discretized Stieltjes procedure
    on m Gauss-Legendre points of each interval, then the eigen-decomposition of the Jacobi matrix."""
    xi, om = np.polynomial.legendre.leggauss(m)
    half = ((b - a) / 2.0)[:, None]
    x = ((a + b) / 2.0)[:, None] + half * xi
    w = half * om * np.exp(-0.5 * x * x) / SQRT2PI
    alpha, beta = np.zeros((len(a), n)), np.zeros((len(a), n))
    p_prev, p = np.zeros_like(x), np.ones_like(x)
    norm_prev, norm = None, w.sum(axis=1)
    mass = norm.copy()
    for k in range(n):
        alpha[:, k] = (w * x * p * p).sum(axis=1) / np.maximum(norm, 1e-300)
        if k:
            beta[:, k] = norm / np.maximum(norm_prev, 1e-300)
        p_prev, p = p, (x - alpha[:, k:k + 1]) * p - beta[:, k:k + 1] * p_prev
        norm_prev, norm = norm, (w * p * p).sum(axis=1)
    jac = np.zeros((len(a), n, n))
    idx = np.arange(n)
    jac[:, idx, idx] = alpha
    jac[:, idx[1:], idx[:-1]] = jac[:, idx[:-1], idx[1:]] = np.sqrt(np.maximum(beta[:, 1:], 0.0))
    nodes, vecs = np.linalg.eigh(jac)
    return nodes, mass[:, None] * vecs[:, 0, :] ** 2


def _pieces(session: Session, base: np.ndarray, theta: np.ndarray, cuts: list[np.ndarray], keep) -> np.ndarray:
    """Sum over the kept pieces [cuts_j, cuts_j+1] of each line of the restricted Gauss rule; keep(j) selects pieces."""
    seg_line, seg_a, seg_b = [], [], []
    for i, c in enumerate(cuts):
        for j in range(len(c) - 1):
            if keep(i, j):
                seg_line.append(i)
                seg_a.append(c[j])
                seg_b.append(c[j + 1])
    res = np.zeros(len(cuts))
    if not seg_line:
        return res
    seg_line = np.array(seg_line)
    u, wts = truncated_gauss(np.array(seg_a), np.array(seg_b))
    d = base.shape[1]
    pv = session.query((base[seg_line][:, None, :] + u[:, :, None] * theta).reshape(-1, d)).reshape(len(seg_line), -1)
    np.add.at(res, seg_line, (pv * wts).sum(axis=1))
    return res


def _locate_zero(session, theta, base, a, b, fb):
    """Boundary between a zero point a and a non-zero point b (value fb) on each line: bisection, with secant steps
    along the non-zero branch once two non-zero points are known (the Newton step of numerical smoothing)."""
    b2, fb2 = np.full_like(b, np.nan), np.full_like(fb, np.nan)
    active = np.ones(len(b), dtype=bool)
    last = np.full_like(b, np.nan)
    for _ in range(BISECT):
        i = np.nonzero(active)[0]
        if len(i) == 0:
            break
        slope = np.isfinite(fb2[i]) & (np.abs(fb[i] - fb2[i]) > 1e-12 * np.abs(fb[i]))
        with np.errstate(divide='ignore', invalid='ignore'):
            sec = b[i] - fb[i] * (b[i] - b2[i]) / (fb[i] - fb2[i])
        lo, hi = np.minimum(a[i], b[i]), np.maximum(a[i], b[i])
        use = slope & (sec > lo) & (sec < hi)
        r = np.where(use, sec, 0.5 * (a[i] + b[i]))
        fr = session.query(base[i] + r[:, None] * theta)
        zero = fr == 0.0
        a[i] = np.where(zero, r, a[i])
        b2[i], fb2[i] = np.where(zero, b2[i], b[i]), np.where(zero, fb2[i], fb[i])
        b[i], fb[i] = np.where(zero, b[i], r), np.where(zero, fb[i], fr)
        done = (np.abs(b[i] - a[i]) < 1e-10) | (use & (np.abs(r - last[i]) < 1e-10))
        last[i] = np.where(use, r, np.nan)
        active[i[done]] = False
    slope = np.isfinite(fb2) & (np.abs(fb - fb2) > 1e-12 * np.abs(fb))
    with np.errstate(divide='ignore', invalid='ignore'):
        sec = b - fb * (b - b2) / (fb - fb2)
    inside = slope & (sec >= np.minimum(a, b)) & (sec <= np.maximum(a, b))
    return np.where(inside, sec, 0.5 * (a + b))


def zero_lines(session: Session, theta: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Numerical smoothing along theta for functions that vanish on part of each line (option payoffs)."""
    n, d = base.shape
    x, w = np.polynomial.hermite_e.hermegauss(PROBES)
    vals = session.query((base[:, None, :] + x[None, :, None] * theta).reshape(-1, d)).reshape(n, PROBES)
    out = vals @ (w / SQRT2PI)
    zero = vals == 0.0
    out[zero.all(axis=1)] = 0.0
    switch = zero[:, :-1] != zero[:, 1:]
    li, ki = np.nonzero(switch)
    if len(li) == 0:
        return out
    lo_zero = zero[li, ki]
    a = np.where(lo_zero, x[ki], x[ki + 1])
    b = np.where(lo_zero, x[ki + 1], x[ki])
    fb = np.where(lo_zero, vals[li, ki + 1], vals[li, ki])
    bnd = _locate_zero(session, theta, base[li], a, b, fb)
    lines = np.unique(li)
    cuts = [np.concatenate([[-U_MAX], np.sort(bnd[li == i]), [U_MAX]]) for i in lines]
    res = _pieces(session, base[lines], theta, cuts, lambda i, j: zero[lines[i], 0] == (j % 2 == 1))
    out[lines] = res
    return out


def jump_lines(session: Session, theta: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Lines with at most one dominant jump: Gauss-Hermite probes plus far-tail probes; the largest value gap between
    neighbouring probes brackets the jump, bisection on the value gap locates it, and both sides are integrated by the
    restricted Gauss rules. Lines whose largest gap is not a spike keep the Gauss-Hermite value."""
    n, d = base.shape
    x, w = np.polynomial.hermite_e.hermegauss(PROBES)
    grid = np.concatenate([-np.array(TAIL_PROBES[::-1]), x, np.array(TAIL_PROBES)])
    vals = session.query((base[:, None, :] + grid[None, :, None] * theta).reshape(-1, d)).reshape(n, len(grid))
    inner = slice(len(TAIL_PROBES), len(TAIL_PROBES) + PROBES)
    out = vals[:, inner] @ (w / SQRT2PI)
    gaps = np.abs(np.diff(vals, axis=1))
    j = np.argmax(gaps, axis=1)
    rows = np.arange(n)
    typical = np.median(gaps, axis=1)
    jump = gaps[rows, j] > SPIKE * np.maximum(typical, 1e-12 * np.abs(vals).max(axis=1))
    i = np.nonzero(jump)[0]
    if len(i) == 0:
        return out
    a, b = grid[j[i]].copy(), grid[j[i] + 1].copy()
    fa, fb = vals[i, j[i]].copy(), vals[i, j[i] + 1].copy()
    for _ in range(BISECT):
        mid = 0.5 * (a + b)
        fm = session.query(base[i] + mid[:, None] * theta)
        left = np.abs(fm - fa) < np.abs(fm - fb)
        a, fa = np.where(left, mid, a), np.where(left, fm, fa)
        b, fb = np.where(left, b, mid), np.where(left, fb, fm)
    cut = 0.5 * (a + b)
    cuts = [np.array([-U_MAX, c, U_MAX]) for c in cut]
    out[i] = _pieces(session, base[i], theta, cuts, lambda _i, _j: True)
    return out


def normal_quantile(s):
    return special.ndtri(s)


# ---------------------------------------------------------------- preintegration

def _line_count(session: Session, cost: float) -> int:
    return pow2(int(session.remaining / cost))


def preint(session: Session) -> float:
    d, seed = session.d, session.seed
    grads, vals, z = gradients(session, pilot_size(session), seed + 1)
    stein = ((vals - vals.mean())[:, None] * z).mean(axis=0)
    full = eigenbasis(grads, stein)
    lines = _line_count(session, SIMPSON_MIN)
    per_line = session.remaining // lines
    origins = sobol_normal(d - 1, lines, seed) @ full[:, 1:].T
    dirs = np.broadcast_to(full[:, 0], origins.shape).copy()
    return float(simpson_lines(session, origins, dirs, normal_quantile, per_line).mean())


def _chunked_lines(session: Session, integrate, theta: np.ndarray, comp: np.ndarray, seed: int, reserve: int) -> float:
    """Lines at net points of the complement: the line count is the largest power of two affordable at the cost per line
    measured on a first chunk, with a reserve per line for the worst case."""
    d = session.d
    cand = sobol_normal(d - 1, pow2(max(1, session.remaining // PROBES)), seed) @ comp.T
    start = session.used
    k = min(128, len(cand), max(1, session.remaining // reserve))
    vals = list(integrate(session, theta, cand[:k]))
    cost = max(session.used - start, 1) / k
    target = min(len(cand), pow2(max(1, int((session.budget - start) / (1.1 * cost)))))
    while len(vals) < target:
        k = min(128, target - len(vals), session.remaining // reserve)
        if k <= 0:
            break
        vals += list(integrate(session, theta, cand[len(vals):len(vals) + k]))
    return float(np.mean(vals[:pow2(len(vals))]))


def preint0(session: Session) -> float:
    d, seed = session.d, session.seed
    grads, vals, z = gradients(session, pilot_size(session), seed + 1)
    full = eigenbasis(grads, ((vals - vals.mean())[:, None] * z).mean(axis=0))
    if not 0.05 <= float(np.mean(vals == 0.0)) <= 0.95:
        return float(session.query(sobol_normal(d, pow2(session.remaining), seed) @ full.T).mean())
    return _chunked_lines(session, zero_lines, full[:, 0], full[:, 1:], seed, PROBES + 2 * (BISECT + PIECE_NODES))


def _spike_pilot(session: Session, seed: int, n: int):
    """Points at several scales (equal shares of n), their values, the log density of the scale mixture, and the hits
    (values above the median by SPIKE median absolute deviations)."""
    d = session.d
    per = max(1, n // len(CE_SCALES))
    x = np.concatenate([sobol_normal(d, per, seed + 10 + i) * sc for i, sc in enumerate(CE_SCALES)])
    fx = session.query(x)
    r2 = np.sum(x * x, axis=1)
    log_q = special.logsumexp(np.stack([-0.5 * r2 / sc ** 2 - d * math.log(sc) for sc in CE_SCALES]), axis=0) \
        - math.log(len(CE_SCALES)) - 0.5 * d * math.log(2 * math.pi)
    return x, fx, log_q


def _hits(fx: np.ndarray, ref: np.ndarray | None = None):
    base = fx if ref is None else ref
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med))) + 1e-12
    return fx > med + SPIKE * mad + 1e-9 * abs(med), med


def tailpre(session: Session) -> float:
    d, seed = session.d, session.seed
    x, fx, log_q = _spike_pilot(session, seed, CE_STAGE)
    hit, med = _hits(fx)
    if hit.sum() < 3:
        return gpca(session)
    w = np.exp(_log_phi(x[hit]) - log_q[hit]) * (fx[hit] - med)
    theta = (w @ x[hit]) / w.sum()
    grads = gradients(session, max(1, min(16, session.remaining // (8 * (d + 1)))), seed + 1)[0]
    basis = complete(theta, grads)
    reserve = PROBES + len(TAIL_PROBES) * 2 + BISECT + 2 * PIECE_NODES
    return _chunked_lines(session, jump_lines, basis[:, 0], basis[:, 1:], seed, reserve)


# ---------------------------------------------------------------- directional simulation

def ds(session: Session) -> float:
    d, seed = session.d, session.seed
    pairs = pow2(session.remaining // (2 * SIMPSON_MIN))
    per_line = session.remaining // (2 * pairs)
    g = sobol_normal(d, pairs, seed)
    u = g / np.linalg.norm(g, axis=1, keepdims=True)
    dirs = np.concatenate([u, -u])
    quantile = lambda s: stats.chi.ppf(s, d)  # noqa: E731
    return float(simpson_lines(session, np.zeros_like(dirs), dirs, quantile, per_line).mean())


# ---------------------------------------------------------------- cross-entropy importance sampling

def _log_phi(x: np.ndarray) -> np.ndarray:
    return -0.5 * np.sum(x * x, axis=1) - 0.5 * x.shape[1] * math.log(2 * math.pi)


class Proposal:
    """N(mu, Sigma) with Sigma = s2 (I - U U^T) + U diag(lam) U^T (U orthonormal columns, s2 the bulk variance)."""

    def __init__(self, mu: np.ndarray, u: np.ndarray, lam: np.ndarray, s2: float = 1.0):
        self.mu, self.u, self.lam, self.s2 = mu, u, lam, s2

    def draw(self, z: np.ndarray) -> np.ndarray:
        zu = z @ self.u
        s = math.sqrt(self.s2)
        return self.mu + s * z + (zu * (np.sqrt(self.lam) - s)) @ self.u.T

    def log_pdf(self, x: np.ndarray) -> np.ndarray:
        d, k = x.shape[1], len(self.lam)
        y = x - self.mu
        yu = y @ self.u
        quad = (np.sum(y * y, axis=1) - np.sum(yu * yu, axis=1)) / self.s2 + np.sum(yu * yu / self.lam, axis=1)
        logdet = (d - k) * math.log(self.s2) + float(np.sum(np.log(self.lam)))
        return -0.5 * quad - 0.5 * logdet - 0.5 * d * math.log(2 * math.pi)


def _bulk(lam: np.ndarray, keep: np.ndarray, n: float) -> float:
    """Variance for the directions not kept: their mean eigenvalue (inflated by 1.2, at most 1) when it is below 0.8
    and more than three standard errors from 1, else 1."""
    rest = lam[~keep]
    if len(rest) == 0:
        return 1.0
    s2 = float(np.mean(rest))
    if s2 < 0.8 and abs(math.log(s2)) > 3.0 * math.sqrt(2.0 / max(n * len(rest), 1.0)):
        return min(1.0, 1.2 * s2)
    return 1.0


def _fit(x: np.ndarray, w: np.ndarray) -> Proposal:
    """Weighted Gaussian fit keeping what the hits determine: at most ess / 4 covariance eigen-directions, those whose
    log variance is furthest beyond three standard errors (sqrt(2 / ess)) from zero, and mean components (in that
    eigenbasis) more than three standard errors from zero; everything else stays standard normal."""
    d = x.shape[1]
    w = w / w.sum()
    ess = 1.0 / float(np.sum(w * w))
    mu = w @ x
    cov = (x - mu).T @ ((x - mu) * w[:, None])
    lam, vec = np.linalg.eigh(cov + 1e-12 * np.eye(d))
    lam = np.maximum(lam, 1e-6)
    score = np.abs(np.log(lam)) / (3.0 * math.sqrt(2.0 / max(ess, 1.0)))
    q = math.sqrt(d / max(ess, 1.0))
    keep = (score > 1.0) & ~((lam > max(1.0 - q, 0.0) ** 2) & (lam < (1.0 + q) ** 2))
    cap = int(ess // 4)
    if keep.sum() > cap:
        idx = np.argsort(np.where(keep, score, -1.0))[::-1][:cap]
        keep = np.zeros(d, dtype=bool)
        keep[idx] = True
    s2 = _bulk(lam, keep, ess)
    coef = vec.T @ mu
    var = np.where(keep, lam, s2)
    coef = np.where(keep | (np.abs(coef) > 3.0 * np.sqrt(var / max(ess, 1.0))), coef, 0.0)
    return Proposal(vec @ coef, vec[:, keep], 1.2 * lam[keep], s2)


def _conditional_chains(session: Session, starts: np.ndarray, steps: int, is_hit, seed: int):
    """Samples of the standard normal law restricted to the hit set: preconditioned Crank-Nicolson chains
    x' = r x + sqrt(1 - r^2) xi started at hits, a move kept only if x' is a hit (reversible for that law in any
    dimension; Cotter, Roberts, Stuart, White 2013); the step sqrt(1 - r^2) adapts toward acceptance 0.4. Returns the
    states after a burn-in of a fifth of the rounds and the number of chains."""
    rng = np.random.default_rng([seed, 41])
    x = starts.copy()
    step, states, rounds = 0.5, [], steps // len(x)
    if rounds == 0:
        return x[None]
    for t in range(rounds):
        prop = math.sqrt(1.0 - step * step) * x + step * rng.standard_normal(x.shape)
        acc = is_hit(session.query(prop))
        x[acc] = prop[acc]
        step = float(np.clip(step * math.exp(0.5 * (acc.mean() - 0.4)), 0.005, 1.0))
        if t >= rounds // 5:
            states.append(x.copy())
    return np.stack(states)


def _fit_conditional(states: np.ndarray) -> Proposal:
    """Gaussian proposal from chain states (rounds, chains, d): in the eigenbasis of the pooled covariance, each
    direction's effective sample size comes from its lag-1 autocorrelation (AR(1) integrated time), so directions in
    which the chains did not mix stay standard normal; a variance is kept (inflated by 1.3) when its log is more than
    three standard errors from zero and it lies outside the Marchenko-Pastur bulk of a standard normal sample of the
    median effective size, a mean component when it is more than three standard errors from zero."""
    r, c, d = states.shape
    flat = states.reshape(-1, d)
    mu = flat.mean(axis=0)
    lam, vec = np.linalg.eigh(np.cov(flat.T) + 1e-12 * np.eye(d))
    lam = np.maximum(lam, 1e-8)
    proj = (states - mu) @ vec
    if r > 1:
        rho = np.sum(proj[1:] * proj[:-1], axis=(0, 1)) / np.maximum(np.sum(proj * proj, axis=(0, 1)), 1e-300)
    else:
        rho = np.ones(d)
    rho = np.clip(rho, 0.0, 1.0 - 1e-9)
    n_eff = np.clip(r * c * (1.0 - rho) / (1.0 + rho), 1.0, r * c)
    q = math.sqrt(d / float(np.median(n_eff)))
    bulk = (lam > max(1.0 - q, 0.0) ** 2) & (lam < (1.0 + q) ** 2)
    keep = (n_eff >= 10.0) & (np.abs(np.log(lam)) > 3.0 * np.sqrt(2.0 / n_eff)) & ~bulk
    s2 = _bulk(lam, keep, float(np.median(n_eff)))
    coef = vec.T @ mu
    var = np.where(keep, lam, s2)
    coef = np.where(np.abs(coef) > 3.0 * np.sqrt(var / n_eff), coef, 0.0)
    return Proposal(vec @ coef, vec[:, keep], 1.3 * lam[keep], s2)


def _rare_setup(session: Session, keep: int | None = None, two_sided: bool = False):
    """Pilot at several scales, then conditional chains from the most likely hits, leaving `keep` queries (default:
    chains of CE_STAGE steps); None without hits. Hits are values above the median by SPIKE median absolute deviations
    (two_sided: away from it, for a payoff whose median is its non-zero value)."""
    d, seed = session.d, session.seed
    x, fx, _ = _spike_pilot(session, seed, CE_STAGE)
    hit, med = _hits(fx)
    if two_sided:
        hit = np.abs(fx - med) > SPIKE * (float(np.median(np.abs(fx - med))) + 1e-12) + 1e-9 * abs(med)
    if not hit.any():
        x2, fx2, _ = _spike_pilot(session, seed + 100, CE_STAGE)
        hit2, _ = _hits(fx2, fx[~hit])
        x, fx, hit = np.concatenate([x, x2]), np.concatenate([fx, fx2]), np.concatenate([hit, hit2])
        if not hit.any():
            return None
    ref = fx[~hit]
    _, med = _hits(ref)
    delta = SPIKE * (float(np.median(np.abs(ref - med))) + 1e-12) + 1e-9 * abs(med)
    is_hit = (lambda v: np.abs(v - med) > delta) if two_sided else (lambda v: v > med + delta)
    hx = x[hit]
    order = np.argsort(np.sum(hx * hx, axis=1))
    chains = min(32, max(8, len(hx)))
    starts = hx[order[np.arange(chains) % len(hx)]]
    steps = CE_STAGE if keep is None else session.remaining - keep
    prop = _fit_conditional(_conditional_chains(session, starts, steps, is_hit, seed))
    return prop, is_hit, med


def rareis(session: Session) -> float:
    """Adaptive importance sampling from conditional samples (Au and Beck 1999): pilot, conditional chains, a Gaussian
    proposal fitted to them, one refit on the proposal's own draws (likelihood-ratio weights), then the main phase as
    a defensive mixture with the standard normal."""
    d, seed = session.d, session.seed
    setup = _rare_setup(session, keep=sum(CE_MAIN) + CE_STAGE)
    if setup is None:
        return gpca(session)
    prop, is_hit, med = setup
    y = prop.draw(sobol_normal(d, CE_STAGE, seed + 20))
    fy = session.query(y)
    hit = is_hit(fy)
    if hit.sum() >= 8:
        prop = _fit(y[hit], np.exp(_log_phi(y[hit]) - prop.log_pdf(y[hit])) * np.maximum(fy[hit] - med, 1e-300))
    n0, n1 = CE_MAIN
    if session.remaining < n0 + n1:
        n0 = pow2(session.remaining // 5)
        n1 = pow2(session.remaining - n0)
    total = n0 + n1
    pts = np.concatenate([sobol_normal(d, n0, seed + 30), prop.draw(sobol_normal(d, n1, seed + 31))])
    vals = session.query(pts)
    ratio = np.exp(prop.log_pdf(pts) - _log_phi(pts))
    return float(np.mean(vals / (n0 / total + (n1 / total) * ratio)))


def tailpre2(session: Session) -> float:
    """Preintegration for a jump along an unknown monotone direction: the direction is the mean of the conditional law
    on the hit side (from rareis's chains), the lines as in tailpre."""
    d, seed = session.d, session.seed
    setup = _rare_setup(session, two_sided=True)
    if setup is None:
        return gpca(session)
    prop = setup[0]
    if not np.any(prop.mu):
        return gpca(session)
    grads = gradients(session, max(1, min(16, session.remaining // (8 * (d + 1)))), seed + 1)[0]
    basis = complete(prop.mu, grads)
    reserve = PROBES + len(TAIL_PROBES) * 2 + BISECT + 2 * PIECE_NODES
    return _chunked_lines(session, jump_lines, basis[:, 0], basis[:, 1:], seed, reserve)


def ceis(session: Session) -> float:
    d, seed = session.d, session.seed
    x, fx, log_q = _spike_pilot(session, seed, CE_STAGE)
    hit, med = _hits(fx)
    if hit.sum() < 3:
        return gpca(session)
    ref = fx[~hit]
    prop = _fit(x[hit], np.exp(_log_phi(x[hit]) - log_q[hit]) * (fx[hit] - med))
    stage = 0
    while session.remaining >= sum(CE_MAIN) + CE_STAGE:
        y = prop.draw(sobol_normal(d, CE_STAGE, seed + 20 + stage))
        fy = session.query(y)
        keep, _ = _hits(fy, ref)
        stage += 1
        if keep.sum() >= 3:
            prop = _fit(y[keep], np.exp(_log_phi(y[keep]) - prop.log_pdf(y[keep])) * (fy[keep] - med))
    n0, n1 = CE_MAIN
    if session.remaining < n0 + n1:
        n0, n1 = pow2(session.remaining // 5), pow2(session.remaining - pow2(session.remaining // 5))
    pts = np.concatenate([sobol_normal(d, n0, seed + 30), prop.draw(sobol_normal(d, n1, seed + 31))])
    vals = session.query(pts)
    total = n0 + n1
    ratio = np.exp(prop.log_pdf(pts) - _log_phi(pts))
    return float(np.mean(vals / (n0 / total + (n1 / total) * ratio)))


def by_family(session: Session) -> float:
    return METHODS[FAMILY_METHOD.get(session.init.get('family'), 'gpca')](session)


METHODS = {'gpca': gpca, 'preint': preint, 'preint0': preint0, 'tailpre': tailpre, 'tailpre2': tailpre2, 'ds': ds,
           'ceis': ceis, 'rareis': rareis, 'family': by_family}


def choose(session: Session) -> str:
    fixed = Path(__file__).with_name('method.txt')
    return fixed.read_text().strip() if fixed.exists() else 'family'


def main():
    session = Session()
    session.result(METHODS[choose(session)](session))


if __name__ == '__main__':
    main()
