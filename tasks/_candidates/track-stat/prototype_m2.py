#!/usr/bin/env python3
"""
G2/G3 Numerical Headroom Prototype for FrontierAM Dual-Track Candidate (Track A):
  OP-00065: A critical number of frequencies for weak recovery in multi-frequency synchronization
  Primary references:
    - Zhangsong Li, arXiv:2601.20522 (2026), Theorem 1.5 & Remark 1.7
    - Kireeva, Bandeira & Kunisky, Appl. Comput. Harmon. Anal. (2026), doi:10.1016/j.acha.2026.101880
    - Gao & Zhao, ICML 2019 (PMLR 97:2132-2141), PPE-SPC & MFGPM
    - Perry, Wein, Bandeira & Moitra, Ann. Statist. 46(5) (2018), MF-AMP & statistical threshold

Run with:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/workspace/FrontierAM/.venv-ops/bin/python prototype_m2.py

Evaluates 6 diverse sub-BBP (lambda < 1) multi-frequency synchronization families x 2 regimes:
  - subbbp_mid  : n=80, L=16, lam=0.83 (L/n = 0.20, strictly < BBP=1)
  - subbbp_hard : n=96, L=24, lam=0.77 (L/n = 0.25, deeper below BBP=1)

Interface (blind to family, true phases, true permutation, and heterogeneous channel weights):
  synchronize(Y, lam_hint) -> Hermitian X_hat (or unit phase vector u_hat)

Anti-cheat hollow Hermitian alignment metric (zero diagonal removes the 1/sqrt(n) identity cheat):
  R_hollow(X_hat, x) = |<X_off, x x^* - I>| / (||X_off||_F * sqrt(n*(n-1))) in [0, 1]
  Loss l_i = 1 - max(0, R_hollow) in [0, 1], with exact deterministic 100-pt lower bound 0.
"""

from __future__ import annotations

import math
import time
import numpy as np
from scipy.linalg import eigh


# =============================================================================
# 1. Exact Hollow Gauge-Invariant Overlap & Loss Metric
# =============================================================================

def hollow_phase_overlap(u: np.ndarray, x_true: np.ndarray) -> float:
    """
    Exact hollow Hermitian alignment overlap for rank-1 estimator X_hat = u u^*:
      X_off = u u^* - diag(|u|^2),  T_off = x x^* - I_n
      R_hollow = |<X_off, T_off>| / (||X_off||_F * sqrt(n*(n-1))) in [0, 1].
    For |u_i| = 1, this simplifies to (|<u, x>|^2 - n) / (n*(n-1)) (clipped to [0, 1]).
    A constant/identity matrix gets R_hollow = 0; random u has E[R_hollow] = 0;
    exact recovery u = e^{i alpha} x gets R_hollow = 1.0 exactly.
    """
    n = len(x_true)
    if not np.all(np.isfinite(u)):
        return 0.0
    u_abs2 = np.abs(u) ** 2
    norm_u2 = float(np.sum(u_abs2))
    frob_off2 = norm_u2 * norm_u2 - float(np.sum(u_abs2 * u_abs2))
    if frob_off2 <= 1e-18:
        return 0.0
    inner = abs(np.vdot(u, x_true)) ** 2 - norm_u2
    denom = math.sqrt(frob_off2 * n * (n - 1))
    val = inner / denom
    return max(0.0, min(1.0, float(val)))


# =============================================================================
# 2. Six Diverse Sub-BBP Multi-Frequency Synchronization Families
# =============================================================================

def sample_gue_hollow(rng: np.random.Generator, n: int) -> np.ndarray:
    """Hollow complex GUE(n) Hermitian matrix: off-diag E[|W_ij|^2]=1, diag=0."""
    A = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / math.sqrt(2.0)
    W = np.triu(A, 1)
    return W + W.conj().T


def generate_sync_instance(
    family: str,
    n: int,
    L: int,
    lam_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Generate one multi-frequency synchronization instance:
      Y        : (L, n, n) hollow complex128 Hermitian matrices
      x_true   : (n,) complex128 unit-modulus signal in U(1)^n
      lam_hint : scalar nominal SNR passed to blind algorithms (mean of true lam_vec)
      lam_true : (L,) true per-frequency SNRs (hidden from blind algorithms; used by Oracle)
    """
    if family == "canonical_gue_subbbp":
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
        x = np.exp(1j * theta)
        lam_true = np.full(L, lam_scale, dtype=np.float64)
        Y = np.empty((L, n, n), dtype=np.complex128)
        for k in range(1, L + 1):
            xk = x ** k
            W = sample_gue_hollow(rng, n)
            M = (lam_true[k - 1] / n) * np.outer(xk, xk.conj()) + W / math.sqrt(n)
            np.fill_diagonal(M, 0.0)
            Y[k - 1] = M

    elif family == "cyclic_zm_subbbp":
        M_grp = L + 1
        idx = rng.integers(0, M_grp, size=n)
        theta = 2.0 * math.pi * idx / M_grp
        x = np.exp(1j * theta)
        lam_true = np.full(L, lam_scale, dtype=np.float64)
        Y = np.empty((L, n, n), dtype=np.complex128)
        for k in range(1, L + 1):
            xk = x ** k
            W = sample_gue_hollow(rng, n)
            M = (lam_true[k - 1] / n) * np.outer(xk, xk.conj()) + W / math.sqrt(n)
            np.fill_diagonal(M, 0.0)
            Y[k - 1] = M

    elif family == "sparse_er_graph":
        p_edge = 0.40
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
        x = np.exp(1j * theta)
        mask_u = np.triu(rng.uniform(0.0, 1.0, size=(n, n)) < p_edge, 1)
        A_mask = (mask_u | mask_u.T).astype(np.float64)
        lam_true = np.full(L, lam_scale, dtype=np.float64)
        Y = np.empty((L, n, n), dtype=np.complex128)
        for k in range(1, L + 1):
            xk = x ** k
            W = sample_gue_hollow(rng, n)
            sig = (lam_true[k - 1] / (n * p_edge)) * np.outer(xk, xk.conj())
            M = A_mask * (sig + W / math.sqrt(n * p_edge))
            np.fill_diagonal(M, 0.0)
            Y[k - 1] = M

    elif family == "random_corruption_cryo":
        # Gao & Zhao (ICML 2019) cryo-EM random corruption model:
        # w.p. r = lam/sqrt(n), observe true relative phase e^{ik(th_i-th_j)};
        # w.p. 1-r, observe uniform random angle phi_ij (COUPLED across frequencies k!).
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
        x = np.exp(1j * theta)
        r_clean = min(0.95, lam_scale / math.sqrt(n))
        is_clean = np.triu(rng.uniform(0.0, 1.0, size=(n, n)) < r_clean, 1)
        rand_ang = np.triu(rng.uniform(0.0, 2.0 * math.pi, size=(n, n)), 1)
        true_diff = theta[:, None] - theta[None, :]
        obs_diff = np.where(is_clean, true_diff, rand_ang)
        obs_diff = np.triu(obs_diff, 1)
        obs_diff = obs_diff - obs_diff.T
        lam_true = np.full(L, lam_scale, dtype=np.float64)
        Y = np.empty((L, n, n), dtype=np.complex128)
        for k in range(1, L + 1):
            H = np.exp(1j * k * obs_diff)
            np.fill_diagonal(H, 0.0)
            Y[k - 1] = H / math.sqrt(n)

    elif family == "hetero_harmonic_profile":
        # Unknown non-uniform harmonic SNR profile (weak fundamental ~0.45*lam, peaked mid-band, all < 0.95)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
        x = np.exp(1j * theta)
        ks = np.arange(1, L + 1, dtype=np.float64)
        prof = 0.42 + 0.78 * np.exp(-0.5 * ((ks - 0.38 * L) / (0.26 * L)) ** 2)
        prof = prof / np.mean(prof) * lam_scale
        prof = np.minimum(prof, 0.95)
        lam_true = prof
        Y = np.empty((L, n, n), dtype=np.complex128)
        for k in range(1, L + 1):
            xk = x ** k
            W = sample_gue_hollow(rng, n)
            M = (lam_true[k - 1] / n) * np.outer(xk, xk.conj()) + W / math.sqrt(n)
            np.fill_diagonal(M, 0.0)
            Y[k - 1] = M

    elif family == "heavy_tail_edges":
        # Heavy-tailed Student-t(3.0) complex pairwise noise (unit variance -> exact BBP=1,
        # but heavy edge outliers perturb linear spectral & unclipped AMP!)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
        x = np.exp(1j * theta)
        nu = 3.0
        scale_t = math.sqrt((nu - 2.0) / (2.0 * nu))
        lam_true = np.full(L, lam_scale, dtype=np.float64)
        Y = np.empty((L, n, n), dtype=np.complex128)
        for k in range(1, L + 1):
            xk = x ** k
            R = rng.standard_t(nu, size=(n, n)) * scale_t
            I = rng.standard_t(nu, size=(n, n)) * scale_t
            W = np.triu(R + 1j * I, 1)
            W = W + W.conj().T
            M = (lam_true[k - 1] / n) * np.outer(xk, xk.conj()) + W / math.sqrt(n)
            np.fill_diagonal(M, 0.0)
            Y[k - 1] = M

    else:
        raise ValueError(f"Unknown family: {family}")

    # Apply random vertex permutation for strict structural invariance
    perm = rng.permutation(n)
    x = x[perm]
    Y = Y[:, perm, :][:, :, perm]

    lam_hint = float(np.mean(lam_true))
    return Y, x, lam_hint, lam_true


# =============================================================================
# 3. Published Human Algorithms (Weak, Strong, Exploratory, and Offline Oracle)
# =============================================================================

def _top_eigvec(H: np.ndarray) -> np.ndarray:
    n = H.shape[0]
    _, v = eigh(H, subset_by_index=[n - 1, n - 1])
    return v[:, 0]


def _round_phases(u: np.ndarray) -> np.ndarray:
    mag = np.abs(u)
    return np.where(mag > 1e-12, u / np.maximum(mag, 1e-12), 1.0 + 0.0j)


def _mf_objective(Y: np.ndarray, lam_vec: np.ndarray, z: np.ndarray) -> float:
    L, n, _ = Y.shape
    Z = np.empty((L, n), dtype=np.complex128)
    zk = z.copy()
    for k in range(L):
        Z[k] = zk
        zk = zk * z
    YZ = np.matmul(Y, Z[:, :, None])[..., 0]  # (L, n)
    vals = np.real(np.sum(np.conj(Z) * YZ, axis=1))
    return float(np.dot(lam_vec, vals))


def alg_pca1(Y: np.ndarray, lam_hint: float) -> np.ndarray:
    """Weak human baseline (0-pt anchor): Single-frequency spectral PCA on Y_1."""
    return _round_phases(_top_eigvec(Y[0]))


def alg_hadamard_spectral(Y: np.ndarray, lam_hint: float) -> np.ndarray:
    """Elementary degree-2 frequency contraction: top eigvec of sum_{k=1}^{L-1} conj(Y_k) * Y_{k+1}."""
    M = np.sum(np.conj(Y[:-1]) * Y[1:], axis=0)
    np.fill_diagonal(M, 0.0)
    M = 0.5 * (M + M.conj().T)
    return _round_phases(_top_eigvec(M))


def alg_ppe_spc(Y: np.ndarray, lam_hint: float) -> np.ndarray:
    """Gao & Zhao (ICML 2019), Algorithm 1: PPE-SPC."""
    L, n, _ = Y.shape
    W = np.empty((L, n, n), dtype=np.complex128)
    for k in range(L):
        uk = _top_eigvec(Y[k]) * math.sqrt(n)
        W[k] = np.outer(uk, uk.conj())
    G = 1 << int(math.ceil(math.log2(max(32, 2 * L + 2))))
    buf = np.zeros((G, n, n), dtype=np.complex128)
    buf[1 : L + 1] = W
    per = np.real(np.fft.fft(buf, axis=0))
    phi_hat = (2.0 * math.pi / G) * np.argmax(per, axis=0)
    H_hat = np.exp(1j * phi_hat)
    np.fill_diagonal(H_hat, 0.0)
    H_hat = 0.5 * (H_hat + H_hat.conj().T)
    return _round_phases(_top_eigvec(H_hat))


def alg_entrywise_bayes_spec(Y: np.ndarray, lam_hint: float) -> np.ndarray:
    """Entrywise multi-frequency Bayes posterior denoising across all L channels + spectral extraction."""
    L, n, _ = Y.shape
    G = 1 << int(math.ceil(math.log2(max(32, 2 * L + 2))))
    buf = np.zeros((G, n, n), dtype=np.complex128)
    buf[1 : L + 1] = (2.0 * lam_hint) * Y
    log_p = np.real(np.fft.fft(buf, axis=0))
    log_p -= np.max(log_p, axis=0, keepdims=True)
    p = np.exp(np.maximum(log_p, -50.0))
    p /= np.sum(p, axis=0, keepdims=True)
    M = np.fft.ifft(p, axis=0)[1] * G
    np.fill_diagonal(M, 0.0)
    M = 0.5 * (M + M.conj().T)
    return _round_phases(_top_eigvec(M))


def _mf_amp_core(
    Y: np.ndarray,
    u_unit_init: np.ndarray,
    lam_vec: np.ndarray,
    init_amp: float = 0.55,
    n_iters: int = 40,
    damping: float = 0.30,
) -> tuple[np.ndarray, float]:
    """
    Perry, Wein, Bandeira & Moitra (Ann. Statist. 2018) Multi-Frequency Bayes AMP
    with proper harmonic initialization m[k] = init_amp * u_unit^(k+1) and Onsager correction.
    """
    L, n, _ = Y.shape
    G = 1 << int(math.ceil(math.log2(max(32, 2 * L + 2))))
    u_unit = _round_phases(u_unit_init)
    m = np.empty((L, n), dtype=np.complex128)
    uk = u_unit.copy()
    for k in range(L):
        m[k] = init_amp * uk
        uk = uk * u_unit
    m_prev = np.zeros_like(m)
    b_ons = np.zeros(L, dtype=np.float64)
    buf = np.zeros((G, n), dtype=np.complex128)

    for _ in range(n_iters):
        buf.fill(0.0)
        Ym = np.matmul(Y, m[:, :, None])[..., 0]  # (L, n) batched GEMV
        H = Ym - b_ons[:, None] * m_prev
        buf[1 : L + 1] = (2.0 * lam_vec)[:, None] * H
        log_p = np.real(np.fft.fft(buf, axis=0))
        log_p -= np.max(log_p, axis=0, keepdims=True)
        p = np.exp(np.maximum(log_p, -60.0))
        p /= np.sum(p, axis=0, keepdims=True)
        moments_all = np.fft.ifft(p, axis=0) * G
        m_next = moments_all[1 : L + 1]
        b_next = lam_vec * np.mean(1.0 - np.abs(m_next) ** 2, axis=1)
        m_prev = m.copy()
        m = (1.0 - damping) * m_next + damping * m
        b_ons = b_next

    z_rnd = _round_phases(m[0])
    obj = _mf_objective(Y, lam_vec, z_rnd)
    return m[0], obj


def alg_ppe_amp(Y: np.ndarray, lam_hint: float) -> np.ndarray:
    """Gao & Zhao (ICML 2019) + PWBM (2018): PPE-SPC initialization + Multi-Frequency AMP."""
    L = Y.shape[0]
    lam_vec = np.full(L, lam_hint, dtype=np.float64)
    u, _ = _mf_amp_core(Y, alg_ppe_spc(Y, lam_hint), lam_vec, init_amp=0.55, n_iters=45, damping=0.30)
    return u


def alg_entrybayes_amp(Y: np.ndarray, lam_hint: float) -> np.ndarray:
    """Entrywise Bayes Spectral initialization + Multi-Frequency AMP."""
    L = Y.shape[0]
    lam_vec = np.full(L, lam_hint, dtype=np.float64)
    u, _ = _mf_amp_core(Y, alg_entrywise_bayes_spec(Y, lam_hint), lam_vec, init_amp=0.55, n_iters=45, damping=0.30)
    return u


def alg_multistart_amp(
    Y: np.ndarray, lam_hint: float, rng: np.random.Generator, n_rand: int = 4
) -> np.ndarray:
    """
    Strong published human baseline: Multi-Start Multi-Frequency AMP
    (PPE-SPC + EntryBayes + random restarts) selecting the basin maximizing
    the multi-frequency log-likelihood sum_k lam Re(<Y_k, z^(k)(z^(k))^*>).
    """
    L, n, _ = Y.shape
    lam_vec = np.full(L, lam_hint, dtype=np.float64)
    inits = [
        alg_ppe_spc(Y, lam_hint),
        alg_entrywise_bayes_spec(Y, lam_hint),
    ]
    for _ in range(n_rand):
        inits.append(np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=n)))
    best_u = inits[0]
    best_obj = -1e30
    for x0 in inits:
        u, obj = _mf_amp_core(Y, x0, lam_vec, init_amp=0.55, n_iters=30, damping=0.30)
        if obj > best_obj:
            best_obj = obj
            best_u = u
    return best_u


def alg_anneal_gibbs_amp(Y: np.ndarray, lam_hint: float, rng: np.random.Generator) -> np.ndarray:
    """
    Exploratory stronger solver (demonstrates exploitability of headroom above 50-pt baseline!):
    Combines EntryBayes+PPE warm-started AMP with 2 short annealed sequential-Gibbs chains
    (temperature schedule beta: 0.55 -> 1.65) + MF-AMP polish, picking max multi-frequency likelihood.
    """
    L, n, _ = Y.shape
    lam_vec = np.full(L, lam_hint, dtype=np.float64)
    G = 1 << int(math.ceil(math.log2(max(32, 2 * L + 2))))
    angles = (2.0 * math.pi / G) * np.arange(G)
    ks = np.arange(1, L + 1)[:, None]
    E_tab = np.exp(1j * ks * angles[None, :])
    E_tab_conj = E_tab.conj()

    # Warm-start AMP candidate
    x_eb = alg_entrywise_bayes_spec(Y, lam_hint)
    x_ppe = alg_ppe_spc(Y, lam_hint)
    best_u, best_obj = _mf_amp_core(Y, x_eb, lam_vec, init_amp=0.55, n_iters=32, damping=0.30)
    u2, obj2 = _mf_amp_core(Y, x_ppe, lam_vec, init_amp=0.55, n_iters=32, damping=0.30)
    if obj2 > best_obj:
        best_u, best_obj = u2, obj2

    # 2 annealed Gibbs chains (4 sweeps each) + AMP polish
    for x0 in [_round_phases(best_u), np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=n))]:
        Z = np.empty((L, n), dtype=np.complex128)
        zk = x0.copy()
        for k in range(L):
            Z[k] = zk
            zk = zk * x0
        F = np.matmul(Y, Z[:, :, None])[..., 0]  # (L, n)
        for sw in range(4):
            beta = 0.55 + 1.10 * (sw / 3.0)
            for i in rng.permutation(n):
                coeff = (2.0 * beta * lam_vec) * F[:, i]
                log_p = np.real(coeff @ E_tab_conj)
                log_p -= float(np.max(log_p))
                p = np.exp(np.maximum(log_p, -35.0))
                p /= float(np.sum(p))
                # Faster categorical sampling via searchsorted
                cdf = np.cumsum(p)
                g_new = int(np.searchsorted(cdf, rng.random()))
                if g_new >= G:
                    g_new = G - 1
                z_new = E_tab[:, g_new]
                dz = z_new - Z[:, i]
                Z[:, i] = z_new
                F += Y[:, :, i] * dz[:, None]
        u, obj = _mf_amp_core(Y, Z[0], lam_vec, init_amp=0.75, n_iters=28, damping=0.25)
        if obj > best_obj:
            best_obj = obj
            best_u = u
    return best_u


# --- Offline Oracle Ceiling (KNOWS HIDDEN x_true AND true lam_vec — FORBIDDEN IN COMPETITION) ---

def oracle_bayes_amp(Y: np.ndarray, lam_true: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    """Planted-truth-initialized MF-AMP using true per-channel SNRs (finite-n Bayes basin ceiling)."""
    u, _ = _mf_amp_core(Y, x_true, lam_true, init_amp=0.95, n_iters=45, damping=0.25)
    return u


# =============================================================================
# 4. Scoring & Main Experiment Runner
# =============================================================================

def log_loss(err: float, floor: float = 5e-3, cap: float = 2.30103) -> float:
    return min(math.log10(max(err, floor) / floor), cap)


def score_0_100(E: float, U: float, W: float) -> float:
    if E >= U:
        return 0.0
    if E >= W:
        return 50.0 * (U - E) / (U - W)
    return 100.0 - 50.0 * E / W


def main() -> None:
    t0 = time.perf_counter()

    families = [
        "canonical_gue_subbbp",
        "cyclic_zm_subbbp",
        "sparse_er_graph",
        "random_corruption_cryo",
        "hetero_harmonic_profile",
        "heavy_tail_edges",
    ]
    # Two clean sub-BBP regimes (ALL lambda strictly < 1!):
    #   subbbp_mid  : n=80, L=16, lam=0.83 (L/n = 0.20)
    #   subbbp_hard : n=96, L=24, lam=0.77 (L/n = 0.25)
    regimes = [
        ("subbbp_mid",  80, 16, 0.83),
        ("subbbp_hard", 96, 24, 0.77),
    ]
    M_trials = 10

    method_names = [
        "PCA_1",
        "Hadamard_Spec",
        "PPE_SPC",
        "EntryBayes_Spec",
        "PPE_AMP",
        "EntryBayes_AMP",
        "MultiStart_AMP",
        "AnnealGibbs_AMP",
        "Oracle_BayesAMP",
    ]

    overlaps: dict[str, dict[tuple[str, str], float]] = {m: {} for m in method_names}
    timings: dict[str, float] = {m: 0.0 for m in method_names}

    print("=" * 118)
    print(f"OP-00065 Multi-Frequency Synchronization Headroom Prototype (M={M_trials} trials/cell, hollow metric)")
    print("=" * 118)

    for r_idx, (rname, n, L, lam_sc) in enumerate(regimes):
        for f_idx, fam in enumerate(families):
            rng = np.random.default_rng(20261202 + 1000 * r_idx + 41 * f_idx)
            vals = {m: [] for m in method_names}

            for _ in range(M_trials):
                Y, x_true, lam_hint, lam_true = generate_sync_instance(fam, n, L, lam_sc, rng)

                for mname, fn in [
                    ("PCA_1", lambda: alg_pca1(Y, lam_hint)),
                    ("Hadamard_Spec", lambda: alg_hadamard_spectral(Y, lam_hint)),
                    ("PPE_SPC", lambda: alg_ppe_spc(Y, lam_hint)),
                    ("EntryBayes_Spec", lambda: alg_entrywise_bayes_spec(Y, lam_hint)),
                    ("PPE_AMP", lambda: alg_ppe_amp(Y, lam_hint)),
                    ("EntryBayes_AMP", lambda: alg_entrybayes_amp(Y, lam_hint)),
                    ("MultiStart_AMP", lambda: alg_multistart_amp(Y, lam_hint, rng, n_rand=4)),
                    ("AnnealGibbs_AMP", lambda: alg_anneal_gibbs_amp(Y, lam_hint, rng)),
                    ("Oracle_BayesAMP", lambda: oracle_bayes_amp(Y, lam_true, x_true)),
                ]:
                    ts = time.perf_counter()
                    u_hat = fn()
                    timings[mname] += time.perf_counter() - ts
                    vals[mname].append(hollow_phase_overlap(u_hat, x_true))

            for mname in method_names:
                overlaps[mname][(fam, rname)] = float(np.mean(vals[mname]))

    short = {
        "PCA_1": "PCA_1",
        "Hadamard_Spec": "HadSpec",
        "PPE_SPC": "PPE_SPC",
        "EntryBayes_Spec": "EB_Spec",
        "PPE_AMP": "PPE+AMP",
        "EntryBayes_AMP": "EB+AMP",
        "MultiStart_AMP": "MS_AMP",
        "AnnealGibbs_AMP": "GibbsAMP",
        "Oracle_BayesAMP": "OrcAMP",
    }

    print("\n--- Mean Hollow Alignment Overlap R_hollow in [0, 1] (HIGHER is better; exact truth = 1.0) ---")
    hdr = f"{'Family':<24} {'Regime':<11} | " + " ".join(f"{short[m]:>8}" for m in method_names)
    print(hdr)
    print("-" * len(hdr))
    for fam in families:
        for rname, _, _, _ in regimes:
            row = f"{fam:<24} {rname:<11} | " + " ".join(
                f"{overlaps[m][(fam, rname)]:8.3f}" for m in method_names
            )
            print(row)

    # Aggregate Error:
    #   Linear loss: E_lin = mean_{fam, reg} (1 - R_hollow) in [0, 1]
    #   Log loss   : E_log = mean_{fam, reg} min(log10(max(1 - R_hollow, 1e-3)/1e-3), 3.0) in [0, 3.0]
    E_lin, E_lin_m, E_lin_h = {}, {}, {}
    E_log, E_log_m, E_log_h = {}, {}, {}
    for m in method_names:
        E_lin_m[m] = float(np.mean([1.0 - overlaps[m][(fam, "subbbp_mid")] for fam in families]))
        E_lin_h[m] = float(np.mean([1.0 - overlaps[m][(fam, "subbbp_hard")] for fam in families]))
        E_lin[m] = 0.5 * (E_lin_m[m] + E_lin_h[m])

        E_log_m[m] = float(np.mean([log_loss(1.0 - overlaps[m][(fam, "subbbp_mid")]) for fam in families]))
        E_log_h[m] = float(np.mean([log_loss(1.0 - overlaps[m][(fam, "subbbp_hard")]) for fam in families]))
        E_log[m] = 0.5 * (E_log_m[m] + E_log_h[m])

    U_lin = E_lin["PCA_1"]
    published_humans = ["Hadamard_Spec", "PPE_SPC", "EntryBayes_Spec", "PPE_AMP", "EntryBayes_AMP", "MultiStart_AMP"]
    best_h = min(published_humans, key=lambda m: E_lin[m])
    W_lin = E_lin[best_h]

    U_log = E_log["PCA_1"]
    W_log = E_log[best_h]

    print("\n--- Aggregate Summary: E_lin = 1 - R_hollow & E_log (floor=5e-3), 0-100 Anchored Score ---")
    print(f"Linear Anchors: Weak U = {U_lin:.4f} (PCA_1), Strong W = {W_lin:.4f} ({best_h}), Ideal = 0.0000")
    print(f"Log    Anchors: Weak U = {U_log:.4f} (PCA_1), Strong W = {W_log:.4f} ({best_h}), Ideal = 0.0000")
    print(f"{'Method':<18} | {'E_mid':>6} {'E_hrd':>6} {'E_lin':>6} {'MeanR':>6} | {'Sc_lin':>6} {'Sc_log':>6} | {'Time(s)':>7}")
    print("-" * 88)
    for m in method_names:
        tag = ""
        if m == "PCA_1":
            tag = " [Weak U = 0]"
        elif m == best_h:
            tag = " [Strong W = 50]"
        elif m == "AnnealGibbs_AMP":
            tag = " [Exploratory]"
        elif m.startswith("Oracle"):
            tag = " [Oracle Ceiling]"
        print(
            f"{m:<18} | {E_lin_m[m]:6.4f} {E_lin_h[m]:6.4f} {E_lin[m]:6.4f} {1.0 - E_lin[m]:6.4f} | "
            f"{score_0_100(E_lin[m], U_lin, W_lin):6.2f} {score_0_100(E_log[m], U_log, W_log):6.2f} | "
            f"{timings[m]:6.2f}s{tag}"
        )

    print("\n--- Per-Family Headroom (Mean over 2 regimes, R_hollow): Weak -> Strong -> Exploratory -> Oracle ---")
    for fam in families:
        r_u = 0.5 * (overlaps["PCA_1"][(fam, "subbbp_mid")] + overlaps["PCA_1"][(fam, "subbbp_hard")])
        r_p = 0.5 * (overlaps["PPE_AMP"][(fam, "subbbp_mid")] + overlaps["PPE_AMP"][(fam, "subbbp_hard")])
        r_w = 0.5 * (overlaps[best_h][(fam, "subbbp_mid")] + overlaps[best_h][(fam, "subbbp_hard")])
        r_g = 0.5 * (overlaps["AnnealGibbs_AMP"][(fam, "subbbp_mid")] + overlaps["AnnealGibbs_AMP"][(fam, "subbbp_hard")])
        r_o = 0.5 * (overlaps["Oracle_BayesAMP"][(fam, "subbbp_mid")] + overlaps["Oracle_BayesAMP"][(fam, "subbbp_hard")])
        print(f"  {fam:<24}: PCA_1={r_u:.3f} -> PPE+AMP={r_p:.3f} -> {short[best_h]}={r_w:.3f} -> GibbsAMP={r_g:.3f} -> Oracle={r_o:.3f}")

    print(f"\nTotal prototype wall time: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
