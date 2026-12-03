"""Core convex problem generator, exact-optimum verifier, and scoring utilities for memory-convex-opt v2.

Zero SciPy dependency (pure NumPy + stdlib) so the module imports cleanly in both nexus/.venv and .venv-ops.
All 6 families are mathematically provably:
  - convex on R^d,
  - 1-Lipschitz on the closed Euclidean unit ball B_2^d (||g(x)||_2 <= 1 for all x in B_2^d),
  - non-negative with exact global minimum F(x*) = 0 at a hidden planted x* in B_2^d,
  - rotated by a hidden Haar-distributed orthogonal matrix Q in O(d) (preventing coordinate shortcuts).
"""
from __future__ import annotations

import hashlib
import math
import os
from collections import defaultdict

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

EPS_FLOOR = 1e-8
ERROR_CAP = 8.0  # -log10(EPS_FLOOR)

FAMILIES = (
    'max_affine_chain',
    'memory_trap',
    'ill_cond_quad_l1',
    'max_quadratics',
    'hinge_l1_erm',
    'spectral_pencil',
)


def haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    G = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(G)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s


def project_ball(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    return x / nrm if nrm > 1.0 else x


def memory_budget_bytes(d: int, regime: str) -> int:
    """Exact persistent state budget M in bytes.
    - tight (linear):       64 * d bytes (8*d float64 words)
    - subquadratic:         8 * round(2.8 * d^1.35) bytes (~15*d..22*d float64 words, strictly << d^2)
    """
    if regime == 'tight':
        return int(64 * d)
    if regime == 'subquadratic':
        words = int(round(2.8 * (d ** 1.35)))
        # Ensure strictly > tight and strictly < 0.35 * d^2
        words = max(12 * d, min(words, int(0.35 * d * d)))
        return int(8 * words)
    raise ValueError(regime)


class ConvexInstance:
    """One deterministic, rotated, provably 1-Lipschitz convex instance with exact F(x*) = 0."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.family = str(spec['family'])
        self.d = int(spec['d'])
        self.seed = int(spec['seed'])
        d = self.d
        rng = np.random.default_rng(self.seed)

        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        self.x_star = u * float(rng.uniform(0.55, 0.85))
        self.Q = haar_orthogonal(d, rng)
        hasher = hashlib.sha256()
        hasher.update(np.ascontiguousarray(self.x_star, dtype='<f8').tobytes())
        hasher.update(np.ascontiguousarray(self.Q, dtype='<f8').tobytes())

        if self.family == 'max_affine_chain':
            decay_end = float(spec.get('decay_end', 0.04))
            k_extra = int(spec.get('k_extra', 8))
            K_act = d + k_extra
            scales = np.geomspace(1.0, decay_end, d)
            A_raw = rng.standard_normal((K_act - 1, d)) * scales[None, :]
            w = rng.uniform(0.5, 1.5, size=K_act - 1)
            a_last = -(w[:, None] * A_raw).sum(axis=0) / np.sum(w)
            A_act = np.vstack([A_raw, a_last[None, :]])
            A_act /= float(np.max(np.linalg.norm(A_act, axis=1)))
            K_in = d
            A_in = rng.standard_normal((K_in, d)) * np.geomspace(1.0, 2.0 * decay_end, d)[None, :]
            A_in /= np.maximum(np.linalg.norm(A_in, axis=1, keepdims=True), 1e-12)
            b_in = -rng.uniform(0.005, 0.12, size=K_in)
            self.A = np.ascontiguousarray(np.vstack([A_act, A_in]) @ self.Q.T, dtype=np.float64)
            self.b = np.ascontiguousarray(np.concatenate([np.zeros(K_act), b_in]), dtype=np.float64)
            hasher.update(self.A.tobytes())
            hasher.update(self.b.tobytes())

        elif self.family == 'memory_trap':
            sub_frac = float(spec.get('sub_frac', 0.50))
            self.w_sub = float(spec.get('w_sub', 0.72))
            self.w_chain = 1.0 - self.w_sub
            rem_decay = float(spec.get('rem_decay', 0.02))
            k_sub = max(8, int(round(sub_frac * d)))
            rem = d - k_sub
            self.k_sub = k_sub
            self.sub_scales = np.geomspace(1.0, 0.25, k_sub)
            K_chain = rem + 6
            rem_scales = np.geomspace(1.0, rem_decay, rem)
            C_raw = rng.standard_normal((K_chain - 1, rem)) * rem_scales[None, :]
            w = rng.uniform(0.5, 1.5, size=K_chain - 1)
            c_last = -(w[:, None] * C_raw).sum(axis=0) / np.sum(w)
            C = np.vstack([C_raw, c_last[None, :]])
            C /= float(np.max(np.linalg.norm(C, axis=1)))
            self.C_rem = np.ascontiguousarray(C, dtype=np.float64)
            hasher.update(self.C_rem.tobytes())

        elif self.family == 'ill_cond_quad_l1':
            kappa = float(spec.get('kappa', 2e4))
            l1_share = float(spec.get('l1_share', 0.30))
            self.eigs = np.geomspace(1.0, 1.0 / kappa, d)
            self.Q2 = haar_orthogonal(d, rng)
            self.l1_w = np.geomspace(1.0, 0.05, d)
            self.l1_w /= float(np.linalg.norm(self.l1_w))
            self.alpha_q = 0.5 * (1.0 - l1_share)  # 2 * alpha_q * 1 = 1 - l1_share
            self.beta_l1 = l1_share
            hasher.update(np.ascontiguousarray(self.Q2, dtype='<f8').tobytes())

        elif self.family == 'max_quadratics':
            k_div = int(spec.get('k_div', 3))
            c_share = float(spec.get('c_share', 0.50))
            K = max(14, d // k_div)
            K_act = max(7, K // 2)
            r_h = max(10, d // 3)
            C_raw = rng.standard_normal((K_act - 1, d)) * np.geomspace(1.0, 0.04, d)[None, :]
            w = rng.uniform(0.5, 1.5, size=K_act - 1)
            c_last = -(w[:, None] * C_raw).sum(axis=0) / np.sum(w)
            C_act = np.vstack([C_raw, c_last[None, :]])
            C_act = c_share * (C_act / float(np.max(np.linalg.norm(C_act, axis=1))))

            h_cap = 0.5 * (1.0 - c_share) * 0.96
            self.H_diags, self.H_facs, cs_list, bs_list = [], [], [], []
            for j in range(K):
                dg = np.geomspace(0.3, 1e-4, d) * rng.uniform(0.5, 1.0, size=d)
                B = rng.standard_normal((r_h, d)) * np.geomspace(1.0, 0.03, d)[None, :]
                smax = float(np.linalg.norm(B, ord=2) ** 2 + np.max(dg))
                fac_scale = h_cap / max(smax, 1e-12)
                self.H_diags.append(np.ascontiguousarray(dg * fac_scale, dtype=np.float64))
                self.H_facs.append(np.ascontiguousarray(B * math.sqrt(fac_scale), dtype=np.float64))
                if j < K_act:
                    cs_list.append(C_act[j])
                    bs_list.append(0.0)
                else:
                    cj = rng.standard_normal(d) * np.geomspace(1.0, 0.08, d)
                    cj = c_share * cj / max(float(np.linalg.norm(cj)), 1e-12)
                    cs_list.append(cj)
                    bs_list.append(-float(rng.uniform(0.005, 0.08)))
            self.cs = np.ascontiguousarray(np.array(cs_list), dtype=np.float64)
            self.bs = np.ascontiguousarray(np.array(bs_list), dtype=np.float64)
            hasher.update(self.cs.tobytes())
            hasher.update(self.bs.tobytes())

        elif self.family == 'hinge_l1_erm':
            cov_min = float(spec.get('cov_min', 0.004))
            df_t = float(spec.get('df_t', 3.5))
            n_samp = 4 * d
            cov_sqrt = np.geomspace(1.0, cov_min, d)
            Z = rng.standard_normal((n_samp, d)) * cov_sqrt[None, :]
            scale_t = np.sqrt(df_t / rng.chisquare(df_t, size=n_samp))
            X_rot = Z * scale_t[:, None]
            self.tau = np.ascontiguousarray(rng.uniform(0.2, 1.0, size=n_samp), dtype=np.float64)
            self.l1_w = np.geomspace(1.0, 0.05, d)
            self.l1_w /= float(np.linalg.norm(self.l1_w))
            gamma_raw = float(spec.get('gamma_l1', 0.08))
            L_emp = float(np.mean(np.linalg.norm(X_rot, axis=1))) + gamma_raw
            self.X_erm = np.ascontiguousarray((X_rot @ self.Q.T) / L_emp, dtype=np.float64)
            self.gamma_l1 = gamma_raw / L_emp
            hasher.update(self.X_erm.tobytes())
            hasher.update(self.tau.tobytes())

        elif self.family == 'spectral_pencil':
            m_mat = int(spec.get('m_mat', 24))
            r_mult = int(spec.get('r_mult', 6))
            coord_min = float(spec.get('coord_min', 0.03))
            neg_eigs = -np.geomspace(0.015, 0.4, m_mat - r_mult)
            B0 = np.diag(np.concatenate([np.zeros(r_mult), neg_eigs]))
            coord_scales = np.geomspace(1.0, coord_min, d)
            E = np.zeros((d, m_mat, m_mat), dtype=np.float64)
            for i in range(d):
                G = rng.standard_normal((m_mat, m_mat))
                S = 0.5 * (G + G.T)
                S[:r_mult, :r_mult] -= (float(np.trace(S[:r_mult, :r_mult])) / r_mult) * np.eye(r_mult)
                S /= max(float(np.linalg.norm(S, ord=2)), 1e-12)
                E[i] = S * coord_scales[i]
            L_sp = math.sqrt(float(np.sum(coord_scales ** 2)))
            self.E = np.ascontiguousarray((0.94 / L_sp) * E, dtype=np.float64)
            self.B0 = np.ascontiguousarray((0.94 / L_sp) * B0, dtype=np.float64)
            self.mu_sp = 0.03  # max quad grad norm on ||u||<=2 is 0.06 -> total <= 1.00 exact!
            self.sp_eigs = np.geomspace(1.0, 0.01, d)
            hasher.update(self.E.tobytes())

        else:
            raise ValueError(f'unknown family {self.family}')

        self.instance_sha256 = hasher.hexdigest()
        self.f_init, _ = self.oracle(np.zeros(d, dtype=np.float64))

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
                vj = (
                    0.5 * (float(np.sum(self.H_diags[j] * (z ** 2))) + float(np.sum(Bz ** 2)))
                    + float(np.dot(self.cs[j], z)) + float(self.bs[j])
                )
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


def log10_subopt(f_hat: float, f_init: float, eps_floor: float = EPS_FLOOR, cap: float = ERROR_CAP) -> float:
    if not (math.isfinite(f_hat) and math.isfinite(f_init)) or f_init <= 0.0 or f_hat < -1e-9:
        return cap
    rel = max(max(f_hat, 0.0) / f_init, eps_floor)
    return min(max(math.log10(min(rel, 1.0) / eps_floor), 0.0), cap)


def aggregate(rows: list[dict]) -> dict:
    """Equal-weight mean over families of equal-weight mean over regimes of per-instance log10_subopt."""
    by_fam_reg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        val = float(r.get('log10_subopt', ERROR_CAP)) if r.get('ok') else ERROR_CAP
        by_fam_reg[r['family']][r['regime']].append(val)
    families = {}
    for fam in sorted(by_fam_reg):
        regs = {reg: float(np.mean(vals)) for reg, vals in sorted(by_fam_reg[fam].items())}
        families[fam] = {
            'mean_log10_subopt': float(np.mean(list(regs.values()))),
            'regimes': regs,
        }
    raw = float(np.mean([v['mean_log10_subopt'] for v in families.values()])) if families else ERROR_CAP
    return {'raw_error': raw, 'families': families}


def score_100(raw: float, weak: float, strong: float) -> float:
    if not (math.isfinite(raw) and math.isfinite(weak) and math.isfinite(strong)) or not (0.0 < strong < weak):
        return 0.0
    if raw >= weak:
        return 0.0
    if raw >= strong:
        return 50.0 * (weak - raw) / (weak - strong)
    return max(0.0, min(100.0, 100.0 - 50.0 * raw / strong))
