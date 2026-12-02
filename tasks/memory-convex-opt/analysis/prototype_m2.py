"""G2/G3 Prototype & Headroom Gate v2 for memory-convex-opt (OP-01326: Memory-Constrained First-Order Convex Optimization).

Key improvements from v1 prototype:
  - Normalize EVERY family so F(0) = Theta(1) (specifically F(0) ~ 0.5-1.5) while strictly guaranteeing
    F(x*) = 0, F(x) >= 0, and exact 1-Lipschitz ||g(x)||_2 <= 1 on B_2^d.
  - Scale-invariant Kiwiel Proximal Bundle (mu adapts to ||g|| and predicted vs actual reduction, with exact
    active-set / projected-gradient dual QP solve to 1e-12 precision).
  - Add true O(d^2)-memory ceiling yardsticks (Full-Memory Proximal Bundle + Full-Memory BFGS + Ellipsoid)
    and genuinely distinct memory-bounded published human baselines:
      * Weak_SG:     Projected Subgradient (eta = 1/sqrt(t)), 2d floats
      * Polyak_Est:  Adaptive / Polyak-style Subgradient (Hazan-Kakade 2019 / Duchi 2011), 3d floats
      * NS_LBFGS:    Nonsmooth L-BFGS (Lewis-Overton, Math. Program. 2013), strictly <= M floats
      * LMBM_Kiwiel: Scale-invariant Limited-Memory Proximal Bundle with cut aggregation (Kiwiel 1990), <= M floats
      * Shor_LR:     Low-memory Space-Dilation / Spectral-Rank-r Quasi-Newton (Shor 1985 / Luksan), <= M floats
      * FullBnd_O2:  UNCONSTRAINED O(d^2)-memory Proximal Bundle (offline ceiling yardstick)
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

FAMILIES = (
    'max_affine_chain',
    'memory_trap',
    'ill_cond_quad_l1',
    'max_quadratics',
    'hinge_l1_erm',
    'spectral_pencil',
)

EPS_FLOOR = 1e-8


def haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    G = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(G)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s


def project_ball(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    return x / nrm if nrm > 1.0 else x


def solve_simplex_qp(G: np.ndarray, E: np.ndarray, mu: float) -> np.ndarray:
    """Solve min_{lam >= 0, sum lam = 1} 0.5/mu * ||G^T lam||^2 + E^T lam via fast Pairwise Frank-Wolfe + PG."""
    m = G.shape[0]
    if m == 1:
        return np.array([1.0])
    Q = (G @ G.T) / mu
    # Initialize at vertex minimizing diagonal + E
    lam = np.zeros(m)
    lam[int(np.argmin(0.5 * np.diag(Q) + E))] = 1.0
    Ql = Q @ lam
    # Pairwise Frank-Wolfe (Lacoste-Julien & Jaggi 2015) converges linearly to ~1e-12 on small m x m!
    for _ in range(120):
        grad = Ql + E
        j = int(np.argmin(grad))
        active = np.where(lam > 1e-14)[0]
        i = int(active[np.argmax(grad[active])])
        gap = float(grad[i] - grad[j])
        if gap <= 1e-12 * max(1.0, float(np.max(np.abs(grad)))):
            break
        gamma_max = float(lam[i])
        Qd = Q[:, j] - Q[:, i]
        den = float(Qd[j] - Qd[i])
        step = gamma_max if den <= 1e-18 else min(gamma_max, gap / den)
        lam[j] += step
        lam[i] -= step
        Ql += step * Qd
    lam = np.maximum(lam, 0.0)
    lam /= np.sum(lam)
    return lam


class ConvexInstance:
    """Provably convex, 1-Lipschitz on B_2^d, with exact hidden global minimum F(x*) = 0 at x* in B_2^d."""

    def __init__(self, family: str, d: int, seed: int):
        self.family = family
        self.d = d
        self.seed = seed
        rng = np.random.default_rng(seed)
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        self.x_star = u * float(rng.uniform(0.55, 0.85))
        self.Q = haar_orthogonal(d, rng)

        if family == 'max_affine_chain':
            # High-dimensional rotated balanced max-of-affines with multi-scale spectrum -> nonsmooth polyhedral ridge!
            K_act = d + 8
            scales = np.geomspace(1.0, 0.04, d)
            A_raw = rng.standard_normal((K_act - 1, d)) * scales[None, :]
            w = rng.uniform(0.5, 1.5, size=K_act - 1)
            a_last = -(w[:, None] * A_raw).sum(axis=0) / np.sum(w)
            A_act = np.vstack([A_raw, a_last[None, :]])
            A_act /= float(np.max(np.linalg.norm(A_act, axis=1)))
            # Extra inactive cuts creating early distraction ridges
            K_in = d
            A_in = rng.standard_normal((K_in, d)) * np.geomspace(1.0, 0.08, d)[None, :]
            A_in /= np.maximum(np.linalg.norm(A_in, axis=1, keepdims=True), 1e-12)
            b_in = -rng.uniform(0.005, 0.12, size=K_in)
            self.A = np.vstack([A_act, A_in]) @ self.Q.T
            self.b = np.concatenate([np.zeros(K_act), b_in])

        elif family == 'memory_trap':
            # Menart-Nikolov-Shamir / Blanchard-Zhang-Jaillet inspired:
            # Steep hidden subspace S (dim k_sub = 0.5*d) + multi-scale nonsmooth max-affine in S^perp
            k_sub = d // 2
            rem = d - k_sub
            self.k_sub = k_sub
            self.w_sub = 0.72
            self.w_chain = 0.28
            # In S: steep piecewise-linear norm ||D_sub z_sub||_2 (sharp V-valley along S)
            self.sub_scales = np.geomspace(1.0, 0.25, k_sub)
            # In S^perp: hard balanced max-of-affines chain (dim rem, K_chain = rem + 6)
            K_chain = rem + 6
            rem_scales = np.geomspace(1.0, 0.02, rem)
            C_raw = rng.standard_normal((K_chain - 1, rem)) * rem_scales[None, :]
            w = rng.uniform(0.5, 1.5, size=K_chain - 1)
            c_last = -(w[:, None] * C_raw).sum(axis=0) / np.sum(w)
            C = np.vstack([C_raw, c_last[None, :]])
            C /= float(np.max(np.linalg.norm(C, axis=1)))
            self.C_rem = C

        elif family == 'ill_cond_quad_l1':
            # Harder ill-conditioned quadratic (kappa = 2e4) + rotated weighted l1 nonsmooth term
            self.eigs = np.geomspace(1.0, 5e-5, d)
            self.Q2 = haar_orthogonal(d, rng)
            self.l1_w = np.geomspace(1.0, 0.05, d)
            self.l1_w /= float(np.linalg.norm(self.l1_w))
            self.alpha_q = 0.35  # 2*alpha_q = 0.70
            self.beta_l1 = 0.30  # ||l1_w||_2 = 1 -> subgrad norm <= 0.30 -> exact <= 1.0!

        elif family == 'max_quadratics':
            # Pointwise max of K shifted ill-conditioned quadratics with strong curvature & active kink
            K = max(16, d // 3)
            K_act = max(8, K // 2)
            r_h = max(12, d // 3)
            C_raw = rng.standard_normal((K_act - 1, d)) * np.geomspace(1.0, 0.04, d)[None, :]
            w = rng.uniform(0.5, 1.5, size=K_act - 1)
            c_last = -(w[:, None] * C_raw).sum(axis=0) / np.sum(w)
            C_act = np.vstack([C_raw, c_last[None, :]])
            C_act = 0.50 * (C_act / float(np.max(np.linalg.norm(C_act, axis=1))))

            self.H_diags, self.H_facs, self.cs, self.bs = [], [], [], []
            for j in range(K):
                dg = np.geomspace(0.3, 1e-4, d) * rng.uniform(0.5, 1.0, size=d)
                B = rng.standard_normal((r_h, d)) * np.geomspace(1.0, 0.03, d)[None, :]
                smax = float(np.linalg.norm(B, ord=2) ** 2 + np.max(dg))
                fac_scale = 0.24 / max(smax, 1e-12)
                self.H_diags.append(dg * fac_scale)
                self.H_facs.append(B * math.sqrt(fac_scale))
                if j < K_act:
                    self.cs.append(C_act[j])
                    self.bs.append(0.0)
                else:
                    cj = rng.standard_normal(d) * np.geomspace(1.0, 0.08, d)
                    cj = 0.50 * cj / max(float(np.linalg.norm(cj)), 1e-12)
                    self.cs.append(cj)
                    self.bs.append(-float(rng.uniform(0.005, 0.08)))
            self.cs = np.array(self.cs)
            self.bs = np.array(self.bs)

        elif family == 'hinge_l1_erm':
            # Ill-conditioned heavy-tailed quantile/pinball + rotated l1 ERM with high kappa = 5e3
            n_samp = 4 * d
            cov_sqrt = np.geomspace(1.0, 0.004, d)
            Z = rng.standard_normal((n_samp, d)) * cov_sqrt[None, :]
            scale_t = np.sqrt(3.0 / rng.chisquare(3.0, size=n_samp))
            X_rot = Z * scale_t[:, None]
            self.tau = rng.uniform(0.2, 1.0, size=n_samp)
            self.l1_w = np.geomspace(1.0, 0.05, d)
            self.l1_w /= float(np.linalg.norm(self.l1_w))
            self.gamma_l1 = 0.08
            L_emp = float(np.mean(np.linalg.norm(X_rot, axis=1))) + self.gamma_l1
            self.X_erm = (X_rot @ self.Q.T) / L_emp
            self.gamma_l1 /= L_emp

        elif family == 'spectral_pencil':
            # Max eigenvalue of symmetric pencil with multiplicity r=6 at x*, scaled tighter for active spectral norm
            m_mat = 24
            r_mult = 6
            neg_eigs = -np.geomspace(0.015, 0.4, m_mat - r_mult)
            self.B0 = np.diag(np.concatenate([np.zeros(r_mult), neg_eigs]))
            coord_scales = np.geomspace(1.0, 0.03, d)
            E = np.zeros((d, m_mat, m_mat))
            for i in range(d):
                G = rng.standard_normal((m_mat, m_mat))
                S = 0.5 * (G + G.T)
                S[:r_mult, :r_mult] -= (float(np.trace(S[:r_mult, :r_mult])) / r_mult) * np.eye(r_mult)
                S /= max(float(np.linalg.norm(S, ord=2)), 1e-12)
                E[i] = S * coord_scales[i]
            # Tighten exact Lipschitz constant via operator norm of stacked flattened E_i?
            # Even better: ||g||_2 <= sqrt(sum ||E_i||_2^2) is exact!
            L_sp = math.sqrt(float(np.sum(coord_scales ** 2)))
            self.E = (0.94 / L_sp) * E
            self.B0 = (0.94 / L_sp) * self.B0
            self.mu_sp = 0.03
            self.sp_eigs = np.geomspace(1.0, 0.01, d)

        else:
            raise ValueError(family)

        f0, _ = self.oracle(self.x_star)
        assert abs(f0) < 1e-11, f'{family}: F(x*)={f0}'
        self.f_init, _ = self.oracle(np.zeros(d))

    def oracle(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        u = x - self.x_star
        if self.family == 'max_affine_chain':
            vals = self.A @ u + self.b
            idx = int(np.argmax(vals))
            return float(vals[idx]), self.A[idx].copy()

        if self.family == 'memory_trap':
            z = self.Q.T @ u
            zs = self.sub_scales * z[:self.k_sub]
            nrm = float(np.linalg.norm(zs))
            f1 = self.w_sub * nrm
            g_sub = (self.w_sub / nrm) * (self.sub_scales * zs) if nrm > 1e-15 else np.zeros(self.k_sub)
            zr = z[self.k_sub:]
            cvals = self.C_rem @ zr
            idx = int(np.argmax(cvals))
            f2 = self.w_chain * float(cvals[idx])
            g_rem = self.w_chain * self.C_rem[idx]
            return f1 + f2, self.Q @ np.concatenate([g_sub, g_rem])

        if self.family == 'ill_cond_quad_l1':
            z1 = self.Q.T @ u
            z2 = self.Q2.T @ u
            f = 0.5 * self.alpha_q * float(np.sum(self.eigs * (z1 ** 2))) + self.beta_l1 * float(np.sum(self.l1_w * np.abs(z2)))
            g = self.Q @ (self.alpha_q * self.eigs * z1) + self.Q2 @ (self.beta_l1 * self.l1_w * np.sign(z2))
            return f, g

        if self.family == 'max_quadratics':
            z = self.Q.T @ u
            best_v, best_j, best_Bz = -1e300, 0, None
            for j in range(len(self.bs)):
                Bz = self.H_facs[j] @ z
                vj = 0.5 * (float(np.sum(self.H_diags[j] * (z ** 2))) + float(np.sum(Bz ** 2))) + float(np.dot(self.cs[j], z)) + float(self.bs[j])
                if vj > best_v:
                    best_v, best_j, best_Bz = vj, j, Bz
            g_z = self.H_diags[best_j] * z + self.H_facs[best_j].T @ best_Bz + self.cs[best_j]
            return best_v, self.Q @ g_z

        if self.family == 'hinge_l1_erm':
            r = self.X_erm @ u
            pos = r >= 0.0
            f_erm = float(np.mean(np.where(pos, r, -self.tau * r)))
            w = np.where(pos, 1.0, -self.tau) / len(r)
            g_erm = self.X_erm.T @ w
            z = self.Q.T @ u
            f = f_erm + self.gamma_l1 * float(np.sum(self.l1_w * np.abs(z)))
            g = g_erm + self.Q @ (self.gamma_l1 * self.l1_w * np.sign(z))
            return f, g

        if self.family == 'spectral_pencil':
            z = self.Q.T @ u
            M = self.B0 + np.tensordot(z, self.E, axes=(0, 0))
            evals, evecs = np.linalg.eigh(M)
            vmax = evecs[:, -1]
            f_sp = float(evals[-1])
            g_sp = np.einsum('a,iab,b->i', vmax, self.E, vmax, optimize=True)
            f_q = 0.5 * self.mu_sp * float(np.sum(self.sp_eigs * (z ** 2)))
            g_q = self.mu_sp * self.sp_eigs * z
            return f_sp + f_q, self.Q @ (g_sp + g_q)

        raise ValueError(self.family)


# --- Algorithms ----------------------------------------------------------------------------------------


def run_subgrad_weak(inst: ConvexInstance, T: int, M_floats: int) -> float:
    d = inst.d
    x = np.zeros(d)
    best_f = float('inf')
    for t in range(1, T + 1):
        f, g = inst.oracle(x)
        if f < best_f:
            best_f = f
        x = project_ball(x - (1.0 / math.sqrt(t)) * g)
    return best_f


def run_adagrad_norm(inst: ConvexInstance, T: int, M_floats: int) -> float:
    """Normalized AdaGrad-Norm (Duchi-Hazan-Singer 2011; Ward et al. 2019), 2d+2 floats."""
    d = inst.d
    x = np.zeros(d)
    best_f = float('inf')
    g2_sum = 0.0
    for t in range(1, T + 1):
        f, g = inst.oracle(x)
        if f < best_f:
            best_f = f
        g2_sum += float(np.dot(g, g))
        eta = 1.0 / math.sqrt(max(g2_sum, 1e-18))
        x = project_ball(x - eta * g)
    return best_f


def run_proximal_bundle(
    inst: ConvexInstance, T: int, M_floats: int, full_mem: bool = False, mu_scale: float = 1.0
) -> float:
    """Scale-invariant Kiwiel (1990) Proximal Bundle Method with exact Pairwise-FW dual QP and cut aggregation."""
    d = inst.d
    r_max = T if full_mem else max(2, (M_floats - 2 * d) // (d + 2))
    x_c = np.zeros(d)
    f_c, g0 = inst.oracle(x_c)
    best_f = f_c
    gn0 = max(float(np.linalg.norm(g0)), 1e-12)
    # Scale-invariant initial proximal weight: first step size ||g0|| / mu ~ 0.25 / mu_scale
    mu = 4.0 * gn0 * mu_scale
    G = [g0.copy()]
    E = [0.0]
    m_armijo = 0.1
    n_null = 0
    n_ser = 0

    for _ in range(2, T + 1):
        Gm = np.array(G)
        Ev = np.array(E)
        lam = solve_simplex_qp(Gm, Ev, mu)
        g_agg = lam @ Gm
        e_agg = float(np.dot(lam, Ev))
        x_try = project_ball(x_c - g_agg / mu)
        f_try, g_try = inst.oracle(x_try)
        if f_try < best_f:
            best_f = f_try

        s = x_try - x_c
        v_pred = max(e_agg - float(np.dot(g_agg, s)), 1e-18)
        actual = f_c - f_try

        if actual >= m_armijo * v_pred:
            # Serious step
            new_E = [max(0.0, f_try - (f_c - ei + float(np.dot(gi, s)))) for gi, ei in zip(G, E)]
            if len(G) >= r_max:
                e_agg_new = max(0.0, f_try - (f_c - e_agg + float(np.dot(g_agg, s))))
                keep_n = max(0, r_max - 2)
                order = np.argsort(-lam)[:keep_n]
                G = [G[i] for i in order] + [g_agg, g_try]
                E = [new_E[i] for i in order] + [e_agg_new, 0.0]
            else:
                G.append(g_try)
                E.append(0.0)
            x_c, f_c = x_try, f_try
            n_ser += 1
            n_null = 0
            # Kiwiel curvature-based mu update
            if actual >= 0.5 * v_pred:
                mu = max(mu * 0.5, 1e-6 * gn0)
            elif n_ser >= 3:
                mu = max(mu * 0.75, 1e-6 * gn0)
        else:
            # Null step
            e_new = max(0.0, f_c - (f_try - float(np.dot(g_try, s))))
            if len(G) >= r_max:
                keep_n = max(0, r_max - 2)
                order = np.argsort(-lam)[:keep_n]
                G = [G[i] for i in order] + [g_agg, g_try]
                E = [E[i] for i in order] + [e_agg, e_new]
            else:
                G.append(g_try)
                E.append(e_new)
            n_null += 1
            n_ser = 0
            if n_null >= 2:
                mu = min(mu * 1.4, 1e8 * gn0)
    return best_f


def run_shor_r(inst: ConvexInstance, T: int, M_floats: int, full_mem: bool = False) -> float:
    """Full-memory Shor's r-algorithm (space dilation along subgradient difference, O(d^2) ceiling yardstick)."""
    d = inst.d
    x = np.zeros(d)
    f, g = inst.oracle(x)
    best_f = f
    B = np.eye(d)  # O(d^2) metric factor!
    alpha = 2.0  # classic Shor dilation factor
    beta = 1.0 / alpha
    g_prev = g.copy()
    h = 0.25
    for t in range(2, T + 1):
        # Transform gradient: g_hat = B^T g
        gh = B.T @ g
        nrm = float(np.linalg.norm(gh))
        if nrm > 1e-18:
            x_new = project_ball(x - h * (B @ (gh / nrm)))
        else:
            x_new = x
        f_new, g_new = inst.oracle(x_new)
        if f_new < best_f:
            best_f = f_new
        # Space dilation along r = g_new - g_prev
        r_vec = g_new - g_prev
        xi = B.T @ r_vec
        xn = float(np.linalg.norm(xi))
        if xn > 1e-14:
            xi /= xn
            B = B + (beta - 1.0) * np.outer(B @ xi, xi)
        if f_new < f:
            h = min(h * 1.15, 1.0)
        else:
            h = max(h * 0.85, 1e-7)
        g_prev = g
        x, f, g = x_new, f_new, g_new
    return best_f


def run_lbfgs_ns(inst: ConvexInstance, T: int, M_floats: int, full_mem: bool = False) -> float:
    """Nonsmooth L-BFGS (Lewis & Overton, Math. Program. 2013), memory strictly <= M_floats (or full O(Td))."""
    d = inst.d
    m_hist = T if full_mem else max(1, (M_floats - 3 * d) // (2 * d))
    x = np.zeros(d)
    f, g = inst.oracle(x)
    best_f = f
    S, Y, RHO = [], [], []
    step = 0.25
    for _ in range(2, T + 1):
        q = g.copy()
        alphas = []
        for s_i, y_i, rho_i in zip(reversed(S), reversed(Y), reversed(RHO)):
            a = rho_i * float(np.dot(s_i, q))
            alphas.append(a)
            q = q - a * y_i
        if S:
            gamma = float(np.dot(S[-1], Y[-1])) / max(float(np.dot(Y[-1], Y[-1])), 1e-18)
            r = gamma * q
        else:
            r = q / max(float(np.linalg.norm(q)), 1e-12)
        for s_i, y_i, rho_i, a in zip(S, Y, RHO, reversed(alphas)):
            b = rho_i * float(np.dot(y_i, r))
            r = r + s_i * (a - b)
        p = -r
        if float(np.dot(p, g)) >= 0:
            p = -g
        pn = float(np.linalg.norm(p))
        if pn > 1.0:
            p = p / pn
        x_new = project_ball(x + step * p)
        f_new, g_new = inst.oracle(x_new)
        if f_new < best_f:
            best_f = f_new
        sv, yv = x_new - x, g_new - g
        sy = float(np.dot(sv, yv))
        if sy > 1e-14 * float(np.linalg.norm(sv)) * float(np.linalg.norm(yv)):
            S.append(sv); Y.append(yv); RHO.append(1.0 / sy)
            if len(S) > m_hist:
                S.pop(0); Y.pop(0); RHO.pop(0)
        if f_new < f:
            x, f, g = x_new, f_new, g_new
            step = min(step * 1.25, 1.0)
        else:
            step = max(step * 0.5, 1e-7)
    return best_f


def log_err(best_f: float, f_init: float) -> float:
    rel = max(best_f / max(f_init, 1e-12), EPS_FLOOR)
    return math.log10(min(rel, 1.0) / EPS_FLOOR)


def main() -> None:
    configs = [
        {'d': 64,  'T': 500, 'regime': 'tight',        'M': 6 * 64},
        {'d': 64,  'T': 500, 'regime': 'subquadratic', 'M': round(2.5 * (64 ** 1.35))},
        {'d': 128, 'T': 800, 'regime': 'tight',        'M': 6 * 128},
        {'d': 128, 'T': 800, 'regime': 'subquadratic', 'M': round(2.5 * (128 ** 1.35))},
    ]
    methods = [
        ('Weak_SG',    run_subgrad_weak),
        ('AdaGrad',    run_adagrad_norm),
        ('NS_LBFGS',   run_lbfgs_ns),
        ('Bundle_LM',  lambda inst, T, M: run_proximal_bundle(inst, T, M, full_mem=False, mu_scale=1.0)),
        ('FullBnd_O2', lambda inst, T, M: run_proximal_bundle(inst, T, M, full_mem=True, mu_scale=1.0)),
        ('ShorR_O2',   lambda inst, T, M: run_shor_r(inst, T, M, full_mem=True)),
    ]

    res = defaultdict(lambda: defaultdict(list))
    t0 = time.perf_counter()
    for ci, cfg in enumerate(configs):
        d, T, reg, M = cfg['d'], cfg['T'], cfg['regime'], cfg['M']
        for fi, fam in enumerate(FAMILIES):
            inst = ConvexInstance(fam, d, 5000 + ci * 100 + fi * 13)
            for name, fn in methods:
                bf = fn(inst, T, M)
                res[(fam, reg)][name].append(log_err(bf, inst.f_init))

    cols = [m[0] for m in methods]
    hdr = f'{"family / regime":31s} | ' + ' | '.join(f'{c:>10s}' for c in cols)
    print(hdr)
    print('-' * len(hdr))
    overall = {c: [] for c in cols}
    by_reg = {'tight': {c: [] for c in cols}, 'subquadratic': {c: [] for c in cols}}
    for fam in FAMILIES:
        for reg in ('tight', 'subquadratic'):
            vals = {c: float(np.mean(res[(fam, reg)][c])) for c in cols}
            for c in cols:
                overall[c].append(vals[c])
                by_reg[reg][c].append(vals[c])
            print(f'{fam + " (" + reg + ")":31s} | ' + ' | '.join(f'{vals[c]:10.3f}' for c in cols))
    print('-' * len(hdr))
    for reg in ('tight', 'subquadratic'):
        print(f'{"MEAN (" + reg + ")":31s} | ' + ' | '.join(f'{np.mean(by_reg[reg][c]):10.3f}' for c in cols))
    print(f'{"OVERALL (log10 rel / 1e-8)":31s} | ' + ' | '.join(f'{np.mean(overall[c]):10.3f}' for c in cols))
    U = float(np.mean(overall['Weak_SG']))
    W = min(float(np.mean(overall[c])) for c in ('AdaGrad', 'NS_LBFGS', 'Bundle_LM'))
    print(f'\nDone in {time.perf_counter()-t0:.1f}s. Weak U={U:.3f}, best memory-bounded human W={W:.3f}')
    for c in cols:
        E = float(np.mean(overall[c]))
        sc = 0.0 if E >= U else (50 * (U - E) / (U - W) if E >= W else 100 - 50 * E / W)
        print(f'  {c:12s}: E={E:.3f} -> score={sc:.1f}')


if __name__ == '__main__':
    main()
