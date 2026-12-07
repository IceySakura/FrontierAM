"""Core convex problem generator, exact-optimum verifier, and scoring utilities for memory-convex-opt v3.

v3 data provenance (one of the three admissible categories per family, see statement section 3):

  (B) published generator, parameters inside the range used in the literature -- five convex
      variable-dimension problems from the standard large-scale nonsmooth test collection of
      Haarala, Miettinen & Makela, *Optimization Methods and Software* 19(6) (2004) 673-692, as
      restated in N. Karmitsa, *Test Problems for Large-Scale Nonsmooth Minimization*, Reports of
      the Department of Mathematical Information Technology, Series B 4/2007, University of
      Jyvaskyla (problems 2.1-2.5, the convex ones; reference implementation `testps.f95`):

        maxq            2.1  g(z) = max_i z_i^2                                  g* = 0
        mxhilb          2.2  g(z) = max_i |sum_j z_j / (i + j - 1)|               g* = 0
        chained_lq      2.3  g(z) = sum_i max{-z_i - z_{i+1},
                                              -z_i - z_{i+1} + z_i^2 + z_{i+1}^2 - 1}
                                                                                 g* = -(d-1) sqrt(2)
        chained_cb3_i   2.4  g(z) = sum_i max{z_i^4 + z_{i+1}^2,
                                              (2 - z_i)^2 + (2 - z_{i+1})^2,
                                              2 exp(-z_i + z_{i+1})}             g* = 2(d-1)
        chained_cb3_ii  2.5  g(z) = max{sum_i (z_i^4 + z_{i+1}^2),
                                        sum_i ((2 - z_i)^2 + (2 - z_{i+1})^2),
                                        sum_i 2 exp(-z_i + z_{i+1})}             g* = 2(d-1)

  (C) published hard construction -- the hidden-orthogonal-subspace barrier used by the
      memory-query lower bounds for first-order convex optimization (Marsden, Sharan, Sidford &
      Valiant, STOC 2022 / JACM 2024; Blanchard, Zhang & Jaillet, COLT 2023): a barrier on a hidden
      k-dimensional subspace plus a max-affine chain on its orthogonal complement.

        memory_barrier       g(z) = w ||P_S z|| + (1 - w) max_j (c_j^T P_{S^perp} z)      g* = 0

Admissible transforms (statement section 3; they do not change the problem class):
  hidden Haar rotation Q in O(d), hidden translation of the minimiser to x* in B_2^d, a per-family
  domain scale S > 0, and the affine normalisation below. Concretely every instance is

        F(x) = (g(z* + S * Q^T (x - x*)) - g(z*)) / (S * L)

  with L an explicit upper bound on sup{ ||grad g(z)|| : ||z - z*|| <= S * R }, R = 2 >= sup ||x - x*||.
  Hence every instance is provably
    - convex on R^d (composition of the published convex g with an affine map),
    - 1-Lipschitz on the closed Euclidean unit ball B_2^d,
    - non-negative with exact global minimum F(x*) = 0 at the hidden x* in B_2^d.
  The Lipschitz bound is additionally re-checked numerically at random points by generate.py.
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

EPS_FLOOR = 1e-10
ERROR_CAP = 10.0  # -log10(EPS_FLOOR)
BALL_R = 2.0  # sup over x in B_2^d of ||x - x*|| (||x*|| < 1)

FAMILIES = (
    'maxq',
    'mxhilb',
    'chained_lq',
    'chained_cb3_i',
    'chained_cb3_ii',
    'memory_barrier',
)

# Per-family domain scale S: the unit ball is mapped onto the ball of radius S * BALL_R around the
# published problem's minimiser z*. Fixed on 2026-12-07, before the r3 reference sweep and before any
# model run, by the pre-registered rule "pick the smallest scale in {0.25, 0.5, 1.0, 1.2, 1.5, 1.75,
# 2.0, 3.0, 4.0} at which neither anchor saturates and F(0) stays above 1e-3", measured with the v2 weak reference (projected
# subgradient) and the v2 strong reference (LNN level bundle) on two sample configurations: the
# published tuned method must not reach the 1e-8 floor (strong > 0) and the weak reference must stay
# below the error cap (weak < 8.0). The scan is recorded in references/r3/SELECTION.md section 1.
DOMAIN_SCALE = {
    'maxq': 1.0,
    'mxhilb': 1.0,
    'chained_lq': 0.5,
    'chained_cb3_i': 0.25,
    'chained_cb3_ii': 0.25,
    'memory_barrier': 1.0,
}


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
        words = max(12 * d, min(words, int(0.35 * d * d)))
        return int(8 * words)
    raise ValueError(regime)


class ConvexInstance:
    """One instance: a published convex test function, hidden-rotated, translated and normalised."""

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
        self.S = float(DOMAIN_SCALE[self.family])
        reach = self.S * BALL_R  # sup ||z - z*||

        hasher = hashlib.sha256()
        hasher.update(self.family.encode())
        hasher.update(np.ascontiguousarray(self.x_star, dtype='<f8').tobytes())
        hasher.update(np.ascontiguousarray(self.Q, dtype='<f8').tobytes())

        if self.family == 'maxq':
            # g(z) = max_i z_i^2, z* = 0. |z_i| <= reach  =>  ||grad g|| = 2|z_i| <= 2 * reach.
            self.z_star = np.zeros(d)
            self.L = 2.0 * reach

        elif self.family == 'mxhilb':
            # g(z) = max_i |h_i^T z| with (h_i)_j = 1/(i+j-1) (Hilbert rows), z* = 0.
            # grad g = +-h_i  =>  L = max_i ||h_i||_2 = ||h_1||_2 < pi/sqrt(6).
            idx = np.arange(1, d + 1, dtype=np.float64)
            self.H = np.ascontiguousarray(1.0 / (idx[:, None] + idx[None, :] - 1.0), dtype=np.float64)
            self.z_star = np.zeros(d)
            self.L = float(np.max(np.linalg.norm(self.H, axis=1)))
            hasher.update(self.H.tobytes())

        elif self.family == 'chained_lq':
            # z* = (1/sqrt 2) * 1; each coordinate appears in at most two terms, and the per-term
            # partial derivative is -1 (branch 1) or 2 z_k - 1 (branch 2).
            self.z_star = np.full(d, 1.0 / math.sqrt(2.0))
            zmax = 1.0 / math.sqrt(2.0) + reach
            per_coord = 2.0 * max(1.0, abs(2.0 * zmax - 1.0), abs(-2.0 * zmax - 1.0))
            self.L = per_coord * math.sqrt(d)

        elif self.family in ('chained_cb3_i', 'chained_cb3_ii'):
            # z* = 1; |z_k| <= 1 + reach. Branch gradients: 4 z^3 / 2 z (quartic+square),
            # -2 (2 - z) (shifted squares), +-2 exp(-z_i + z_{i+1}) (exponential).
            self.z_star = np.ones(d)
            zmax = 1.0 + reach
            e_arg = 2.0 * reach  # |-z_i + z_{i+1}| <= |z_i - 1| + |z_{i+1} - 1| <= 2 * reach
            per_branch = max(4.0 * zmax ** 3 + 2.0 * zmax, 2.0 * (2.0 + zmax), 2.0 * math.exp(e_arg))
            self.L = 2.0 * per_branch * math.sqrt(d)

        elif self.family == 'memory_barrier':
            k_sub = max(8, int(round(float(spec.get('sub_frac', 0.5)) * d)))
            self.k_sub = k_sub
            self.w_sub = float(spec.get('w_sub', 0.7))
            rem = d - k_sub
            chain_decay = float(spec.get('chain_decay', 0.02))
            K_chain = rem + 6
            scales = np.geomspace(1.0, chain_decay, rem)
            C_raw = rng.standard_normal((K_chain - 1, rem)) * scales[None, :]
            wts = rng.uniform(0.5, 1.5, size=K_chain - 1)
            c_last = -(wts[:, None] * C_raw).sum(axis=0) / float(np.sum(wts))
            C = np.vstack([C_raw, c_last[None, :]])
            C /= float(np.max(np.linalg.norm(C, axis=1)))  # every row has norm <= 1
            self.C_rem = np.ascontiguousarray(C, dtype=np.float64)
            self.sub_scales = np.geomspace(1.0, 0.25, k_sub)  # norms <= 1 on the barrier block
            self.z_star = np.zeros(d)
            # grad = w * (scaled unit vector on S) + (1 - w) * (row of C on S^perp), blocks orthogonal
            self.L = math.hypot(self.w_sub, 1.0 - self.w_sub)
            hasher.update(self.C_rem.tobytes())

        else:
            raise ValueError(f'unknown family {self.family}')

        self.scale = 1.0 / (self.S * self.L)
        self.g_star = self._g(self.z_star)[0]
        self.instance_sha256 = hasher.hexdigest()
        self.f_init, _ = self.oracle(np.zeros(d, dtype=np.float64))

    # -- the published function g and one of its subgradients, in the problem's own coordinates --
    def _g(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        d = self.d
        if self.family == 'maxq':
            i = int(np.argmax(z * z))
            g = np.zeros(d)
            g[i] = 2.0 * z[i]
            return float(z[i] * z[i]), g

        if self.family == 'mxhilb':
            vals = self.H @ z
            i = int(np.argmax(np.abs(vals)))
            s = 1.0 if vals[i] >= 0.0 else -1.0
            return float(abs(vals[i])), s * self.H[i]

        if self.family == 'chained_lq':
            a, b = z[:-1], z[1:]
            br1 = -a - b
            br2 = -a - b + a * a + b * b - 1.0
            use2 = br2 > br1
            val = float(np.sum(np.where(use2, br2, br1)))
            da = np.where(use2, 2.0 * a - 1.0, -1.0)
            db = np.where(use2, 2.0 * b - 1.0, -1.0)
            g = np.zeros(d)
            np.add.at(g, np.arange(d - 1), da)
            np.add.at(g, np.arange(1, d), db)
            return val, g

        if self.family == 'chained_cb3_i':
            a, b = z[:-1], z[1:]
            t1 = a ** 4 + b * b
            t2 = (2.0 - a) ** 2 + (2.0 - b) ** 2
            t3 = 2.0 * np.exp(-a + b)
            stack = np.vstack([t1, t2, t3])
            which = np.argmax(stack, axis=0)
            val = float(np.sum(stack[which, np.arange(d - 1)]))
            da = np.where(which == 0, 4.0 * a ** 3, np.where(which == 1, -2.0 * (2.0 - a), -t3))
            db = np.where(which == 0, 2.0 * b, np.where(which == 1, -2.0 * (2.0 - b), t3))
            g = np.zeros(d)
            np.add.at(g, np.arange(d - 1), da)
            np.add.at(g, np.arange(1, d), db)
            return val, g

        if self.family == 'chained_cb3_ii':
            a, b = z[:-1], z[1:]
            s1 = float(np.sum(a ** 4 + b * b))
            s2 = float(np.sum((2.0 - a) ** 2 + (2.0 - b) ** 2))
            e = 2.0 * np.exp(-a + b)
            s3 = float(np.sum(e))
            which = int(np.argmax([s1, s2, s3]))
            g = np.zeros(d)
            if which == 0:
                np.add.at(g, np.arange(d - 1), 4.0 * a ** 3)
                np.add.at(g, np.arange(1, d), 2.0 * b)
                return s1, g
            if which == 1:
                np.add.at(g, np.arange(d - 1), -2.0 * (2.0 - a))
                np.add.at(g, np.arange(1, d), -2.0 * (2.0 - b))
                return s2, g
            np.add.at(g, np.arange(d - 1), -e)
            np.add.at(g, np.arange(1, d), e)
            return s3, g

        if self.family == 'memory_barrier':
            k = self.k_sub
            zs = self.sub_scales * z[:k]
            nrm = float(np.linalg.norm(zs))
            f1 = self.w_sub * nrm
            g1 = (self.w_sub / nrm) * (self.sub_scales * zs) if nrm > 1e-15 else np.zeros(k)
            cvals = self.C_rem @ z[k:]
            j = int(np.argmax(cvals))
            f2 = (1.0 - self.w_sub) * float(cvals[j])
            g2 = (1.0 - self.w_sub) * self.C_rem[j]
            return f1 + f2, np.concatenate([g1, g2])

        raise ValueError(self.family)

    def oracle(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        u = self.Q.T @ (x - self.x_star)
        val, grad_z = self._g(self.z_star + self.S * u)
        return self.scale * (val - self.g_star), (self.scale * self.S) * (self.Q @ grad_z)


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
