"""Pre-registered 102-config public sweep for memory-convex-opt v2 r2 strong human reference.

Strictly follows tasks/memory-convex-opt/references/r2/SELECTION.md (written 2026-12-03 08:42 UTC
before any sweep run):
  - Published human methods only (Polyak 1969/1987, CFM 1975, Yang-Lin 2018 RSG, Nesterov 2009
    Dual Averaging, Shor 1985 / Kappel-Kuntsevich 2000 / Liberty 2013 FD, Haarala-Miettinen-Makela
    2004/2007 LMBM, Kiwiel 1985/1990/1995 Proximal & Level Bundle, Lemarechal-Nemirovski-Nesterov
    1995 Level Method, de Oliveira-Sagastizabal 2014, Lemarechal-Sagastizabal 1997 / Luksan-Vlcek
    1999 Variable-Metric Level Bundle, Agmon/Motzkin-Schoenberg/Eremin over-relaxed projection).
  - Evaluates ONLY on v2 samples (12) + public (48) = 60 instances (NEVER touches data/private).
  - Runs EVERY candidate through the exact stateless (init_state, step) bytes-serialization protocol,
    enforcing len(state) <= M_bytes, ||x||_2 <= 1, finite float64, and exact query budget T at every step.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tasks/memory-convex-opt/versions/v2/generation'))
from mco_core import ERROR_CAP, ConvexInstance, FAMILIES, log10_subopt  # noqa: E402


# ---------------------------------------------------------------------------
# Low-level numerical & exact byte-packing helpers
# ---------------------------------------------------------------------------

def project_ball(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    return (x / nrm) if nrm > 1.0 else x


def bpv(d: int, quant: str) -> int:
    """Exact serialized bytes per d-dimensional vector."""
    if quant == 'float64':
        return 8 * d
    if quant == 'float32':
        return 4 * d
    if quant == 'int16':
        return 2 * d + 4  # 1 float32 scale + d int16 entries
    raise ValueError(f'unknown quant {quant}')


def pack_vecs(V: np.ndarray, quant: str) -> bytes:
    """Pack shape (k, d) array into exactly k * bpv(d, quant) bytes."""
    k, d = V.shape
    if k == 0:
        return b''
    if quant == 'float64':
        return np.ascontiguousarray(V, dtype='<f8').tobytes()
    if quant == 'float32':
        return np.ascontiguousarray(V, dtype='<f4').tobytes()
    if quant == 'int16':
        scales = np.max(np.abs(V), axis=1).astype('<f4')
        scales_safe = np.where(scales > 1e-30, scales, np.float32(1e-30)).astype('<f4')
        scaled = (V / scales_safe[:, None].astype(np.float64)) * 32767.0
        Q = np.clip(np.rint(scaled), -32767.0, 32767.0).astype('<i2')
        return scales_safe.tobytes() + np.ascontiguousarray(Q, dtype='<i2').tobytes()
    raise ValueError(f'unknown quant {quant}')


def unpack_vecs(buf: bytes, off: int, k: int, d: int, quant: str) -> tuple[np.ndarray, int]:
    """Unpack k vectors of dimension d into float64 shape (k, d)."""
    if k == 0:
        return np.zeros((0, d), dtype=np.float64), off
    if quant == 'float64':
        V = np.frombuffer(buf, dtype='<f8', count=k * d, offset=off).reshape(k, d).copy()
        return V, off + 8 * k * d
    if quant == 'float32':
        V = np.frombuffer(buf, dtype='<f4', count=k * d, offset=off).reshape(k, d).astype(np.float64)
        return V, off + 4 * k * d
    if quant == 'int16':
        scales = np.frombuffer(buf, dtype='<f4', count=k, offset=off).astype(np.float64)
        off += 4 * k
        Q = np.frombuffer(buf, dtype='<i2', count=k * d, offset=off).reshape(k, d).astype(np.float64)
        off += 2 * k * d
        return Q * (scales[:, None] / 32767.0), off
    raise ValueError(f'unknown quant {quant}')


def quantize_vec(v: np.ndarray, quant: str) -> np.ndarray:
    """Exact round-trip quantization of a single 1D vector."""
    if quant == 'float64':
        return np.asarray(v, dtype=np.float64).copy()
    if quant == 'float32':
        return np.asarray(v, dtype=np.float32).astype(np.float64)
    if quant == 'int16':
        sc = float(np.float32(np.max(np.abs(v))))
        if sc <= 1e-30:
            return np.zeros_like(v, dtype=np.float64)
        q = np.clip(np.rint((v / sc) * 32767.0), -32767.0, 32767.0)
        return q * (sc / 32767.0)
    raise ValueError(f'unknown quant {quant}')


def solve_nnls_qp(Q: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact active-set (Lawson-Hanson) solver for min_{mu >= 0} 0.5 mu^T Q mu - b^T mu."""
    m = len(b)
    if m == 0 or float(np.max(b)) <= 0.0:
        return np.zeros(m, dtype=np.float64)
    Qs = 0.5 * (Q + Q.T)
    diag = np.maximum(np.diag(Qs), 0.0)
    scale = max(float(np.mean(diag)), 1e-18)
    Qreg = Qs + (1e-11 * scale) * np.eye(m, dtype=np.float64)

    mu = np.zeros(m, dtype=np.float64)
    passive = np.zeros(m, dtype=bool)
    tol = 1e-11 * max(1.0, float(np.max(np.abs(b))))
    max_outer = 4 * m + 25
    converged = False

    for _ in range(max_outer):
        grad = Qreg @ mu - b
        if np.all(passive):
            converged = True
            break
        grad_act = np.where(passive, np.inf, grad)
        j = int(np.argmin(grad_act))
        if grad_act[j] >= -tol:
            converged = True
            break
        passive[j] = True

        for _inner in range(4 * m + 25):
            idx = np.flatnonzero(passive)
            if len(idx) == 0:
                break
            Qpp = Qreg[np.ix_(idx, idx)]
            bp = b[idx]
            try:
                zp = np.linalg.solve(Qpp, bp)
            except np.linalg.LinAlgError:
                zp, *_ = np.linalg.lstsq(Qpp, bp, rcond=None)
            if np.all(zp > 0.0):
                mu[:] = 0.0
                mu[idx] = zp
                break
            neg = zp <= 0.0
            denom = mu[idx][neg] - zp[neg]
            ratios = np.where(denom > 1e-30, mu[idx][neg] / denom, 0.0)
            alpha = float(np.min(ratios))
            alpha = min(max(alpha, 0.0), 1.0)
            mu[idx] = mu[idx] + alpha * (zp - mu[idx])
            mu = np.maximum(mu, 0.0)
            drop = idx[mu[idx] <= 1e-15]
            if len(drop) == 0:
                drop = np.array([idx[int(np.argmin(zp))]])
            passive[drop] = False
            mu[drop] = 0.0

    if not converged:
        # Monotone projected Gauss-Seidel polish fallback
        d_inv = 1.0 / np.maximum(np.diag(Qreg), 1e-30)
        for _ in range(40):
            for i in range(m):
                r_i = float(np.dot(Qreg[i], mu)) - b[i]
                mu[i] = max(0.0, mu[i] - r_i * d_inv[i])
    return mu


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the unit simplex (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def solve_simplex_eq_qp(Q: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact active-set solver for min_{theta >= 0, sum(theta) = 1} 0.5 theta^T Q theta + c^T theta."""
    m = len(c)
    if m == 1:
        return np.ones(1, dtype=np.float64)
    Qs = 0.5 * (Q + Q.T)
    diag = np.maximum(np.diag(Qs), 0.0)
    scale = max(float(np.mean(diag)), 1e-18)
    Qreg = Qs + (1e-11 * scale) * np.eye(m, dtype=np.float64)

    # Start at best simplex vertex
    j0 = int(np.argmin(0.5 * np.diag(Qreg) + c))
    theta = np.zeros(m, dtype=np.float64)
    theta[j0] = 1.0
    passive = np.zeros(m, dtype=bool)
    passive[j0] = True
    tol = 1e-11 * max(1.0, float(np.max(np.abs(c))), scale)
    converged = False

    for _ in range(4 * m + 25):
        grad = Qreg @ theta + c
        nu = float(np.dot(theta, grad))
        j = int(np.argmin(grad))
        if grad[j] >= nu - tol:
            converged = True
            break
        passive[j] = True

        for _inner in range(4 * m + 25):
            idx = np.flatnonzero(passive)
            k = len(idx)
            if k <= 1:
                theta[:] = 0.0
                if k == 1:
                    theta[idx[0]] = 1.0
                else:
                    theta[j0] = 1.0
                    passive[j0] = True
                break
            K = np.empty((k + 1, k + 1), dtype=np.float64)
            K[:k, :k] = Qreg[np.ix_(idx, idx)]
            K[:k, k] = 1.0
            K[k, :k] = 1.0
            K[k, k] = 0.0
            rhs = np.empty(k + 1, dtype=np.float64)
            rhs[:k] = -c[idx]
            rhs[k] = 1.0
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
            zp = sol[:k]
            if np.all(zp > 0.0):
                theta[:] = 0.0
                theta[idx] = zp
                theta /= float(np.sum(theta))
                break
            neg = zp <= 0.0
            denom = theta[idx][neg] - zp[neg]
            ratios = np.where(denom > 1e-30, theta[idx][neg] / denom, 0.0)
            alpha = float(np.min(ratios))
            alpha = min(max(alpha, 0.0), 1.0)
            theta[idx] = theta[idx] + alpha * (zp - theta[idx])
            theta = np.maximum(theta, 0.0)
            drop = idx[theta[idx] <= 1e-15]
            if len(drop) == 0:
                drop = np.array([idx[int(np.argmin(zp))]])
            if len(drop) == k:
                # Keep one active coordinate to preserve sum=1
                keep = idx[int(np.argmax(theta[idx]))]
                drop = np.array([i for i in drop if i != keep])
            passive[drop] = False
            theta[drop] = 0.0
            s = float(np.sum(theta))
            if s > 0:
                theta /= s

    if not converged:
        # FISTA polish on simplex
        L = max(float(np.linalg.norm(Qreg, ord=2)), 1e-12)
        y = theta.copy()
        t_f = 1.0
        for _ in range(80):
            g_y = Qreg @ y + c
            th_new = _project_simplex(y - g_y / L)
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
            y = th_new + ((t_f - 1.0) / t_new) * (th_new - theta)
            theta, t_f = th_new, t_new
    return theta


def solve_simplex_qp(Q: np.ndarray, c: np.ndarray, sum_le_one: bool = True) -> np.ndarray:
    """Solve min_{theta >= 0, sum(theta) <= 1 (or == 1)} 0.5 theta^T Q theta + c^T theta."""
    if sum_le_one:
        mu = solve_nnls_qp(Q, -c)
        if float(np.sum(mu)) <= 1.0:
            return mu
    return solve_simplex_eq_qp(Q, c)


def apply_shor_H(U: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    if U.shape[1] == 0:
        return v.copy()
    return v - U @ (s * (U.T @ v))


def update_shor_metric(
    U: np.ndarray,
    s: np.ndarray,
    r_vec: np.ndarray,
    r_max: int,
    beta2: float,
    compress: str,
    s_cap: float = 1.0 - 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact rank-1 Shor contraction + (r+1)x(r+1) eigendecomposition compression (trunc or fd)."""
    rr = float(np.dot(r_vec, r_vec))
    if rr <= 1e-28:
        return U, s
    Hr = apply_shor_H(U, s, r_vec)
    rHr = float(np.dot(r_vec, Hr))
    if rHr <= 1e-16 * rr:
        return U, s

    w = math.sqrt(1.0 - beta2) * (Hr / math.sqrt(rHr))
    if U.shape[1] > 0:
        c1 = U.T @ w
        w_perp = w - U @ c1
        c2 = U.T @ w_perp
        w_perp = w_perp - U @ c2
        c_proj = c1 + c2
    else:
        c_proj = np.zeros(0, dtype=np.float64)
        w_perp = w

    wn = float(np.linalg.norm(w_perp))
    if wn > 1e-13:
        U_aug = np.hstack([U, (w_perp / wn)[:, None]])
        k_cur = U_aug.shape[1]
        M_small = np.zeros((k_cur, k_cur), dtype=np.float64)
        if k_cur > 1:
            M_small[:-1, :-1] = np.diag(s) + np.outer(c_proj, c_proj)
            M_small[:-1, -1] = c_proj * wn
            M_small[-1, :-1] = c_proj * wn
        M_small[-1, -1] = wn * wn
    else:
        if U.shape[1] == 0:
            return U, s
        U_aug = U
        M_small = np.diag(s) + np.outer(c_proj, c_proj)

    evals, evecs = np.linalg.eigh(M_small)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 0.0)
    evecs = evecs[:, idx]

    if len(evals) > r_max:
        if compress == 'fd':
            lam_cut = min(float(evals[r_max]), 0.95)
            gamma_new = max(1.0 - lam_cut, 1e-6)
            s_new = np.clip((evals[:r_max] - lam_cut) / gamma_new, 0.0, s_cap)
        else:
            s_new = np.clip(evals[:r_max], 0.0, s_cap)
        U_new = U_aug @ evecs[:, :r_max]
    else:
        s_new = np.clip(evals, 0.0, s_cap)
        U_new = U_aug @ evecs

    if U_new.shape[1] > 1:
        U_new, _ = np.linalg.qr(U_new, mode='reduced')
    elif U_new.shape[1] == 1:
        nrm = float(np.linalg.norm(U_new[:, 0]))
        if nrm > 1e-14:
            U_new = U_new / nrm
    return U_new, s_new


def lbfgs_apply(S: np.ndarray, Y: np.ndarray, rho: np.ndarray, gamma0: float, v: np.ndarray) -> np.ndarray:
    m = S.shape[0]
    if m == 0:
        return gamma0 * v
    q = v.copy()
    alphas = np.empty(m, dtype=np.float64)
    for i in range(m - 1, -1, -1):
        a = rho[i] * float(np.dot(S[i], q))
        alphas[i] = a
        q -= a * Y[i]
    r = gamma0 * q
    for i in range(m):
        b = rho[i] * float(np.dot(Y[i], r))
        r += S[i] * (alphas[i] - b)
    return r


def compress_bundle(
    G: np.ndarray,
    c: np.ndarray,
    mu: np.ndarray,
    m_max: int,
    p_ref: np.ndarray,
    x_t: np.ndarray,
    f_t: float,
    quant: str,
    agg: str = 'pair_agg',
    keep_last: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress k cuts down to <= m_max cuts, preserving the last cut (g_t, c_t) at G[-1] when keep_last=True."""
    k = G.shape[0]
    if k <= m_max:
        # Quantize only the newly added last cut and anchor at x_t
        G_out = G.copy()
        c_out = c.copy()
        if k > 0:
            gq = quantize_vec(G_out[-1], quant)
            G_out[-1] = gq
            c_out[-1] = f_t - float(np.dot(gq, x_t))
        return G_out, c_out

    # Full Kiwiel aggregation ablation: slot 0 = aggregate cut, slots 1..m_max-1 = newest cuts
    if agg == 'full_agg' and m_max >= 2:
        msum = float(np.sum(mu))
        if msum > 1e-30:
            th = mu / msum
            g_agg = th @ G
            c_agg = float(np.dot(th, c))
        else:
            g_agg = np.mean(G, axis=0)
            c_agg = float(np.mean(c))
        g_agg_q = quantize_vec(g_agg, quant)
        c_agg_q = min(c_agg + float(np.dot(g_agg - g_agg_q, p_ref)), f_t - float(np.dot(g_agg_q, x_t)))
        G_tail = G[-(m_max - 1):].copy()
        c_tail = c[-(m_max - 1):].copy()
        gq = quantize_vec(G_tail[-1], quant)
        G_tail[-1] = gq
        c_tail[-1] = f_t - float(np.dot(gq, x_t))
        return np.vstack([g_agg_q[None, :], G_tail]), np.concatenate([[c_agg_q], c_tail])

    # pair_agg: prefer dropping most-slack inactive cut; if all active, merge 2 smallest-mu cuts (exact Kiwiel agg)
    pool_end = k - 1 if (keep_last and k > 1) else k
    mu_max = float(np.max(mu)) if len(mu) > 0 else 0.0
    inact = [j for j in range(pool_end) if mu[j] <= 1e-12 * max(mu_max, 1e-30)]

    if inact:
        # Drop inactive cut with largest slack at p_ref (most negative g^T p_ref + c)
        vals = G[inact] @ p_ref + c[inact]
        j_drop = inact[int(np.argmin(vals))]
        keep = [j for j in range(k) if j != j_drop]
        G_out = G[keep].copy()
        c_out = c[keep].copy()
    elif pool_end >= 2:
        # All cuts in 0..pool_end-1 are active: merge two smallest positive multipliers
        order = np.argsort(mu[:pool_end])
        a, b = int(order[0]), int(order[1])
        wa, wb = float(mu[a]), float(mu[b])
        wsum = wa + wb
        if wsum > 1e-30:
            g_m = (wa * G[a] + wb * G[b]) / wsum
            c_m = (wa * c[a] + wb * c[b]) / wsum
        else:
            g_m = 0.5 * (G[a] + G[b])
            c_m = 0.5 * (c[a] + c[b])
        g_mq = quantize_vec(g_m, quant)
        c_mq = min(c_m + float(np.dot(g_m - g_mq, p_ref)), f_t - float(np.dot(g_mq, x_t)))
        keep = [j for j in range(k) if j != b]
        G_out = G[keep].copy()
        c_out = c[keep].copy()
        pos_a = keep.index(a)
        G_out[pos_a] = g_mq
        c_out[pos_a] = c_mq
    else:
        G_out = G[-m_max:].copy()
        c_out = c[-m_max:].copy()

    # Ensure last cut (newly added) is exact-anchored quantized
    if G_out.shape[0] > 0:
        gq = quantize_vec(G_out[-1], quant)
        G_out[-1] = gq
        c_out[-1] = f_t - float(np.dot(gq, x_t))
    return G_out, c_out


# ---------------------------------------------------------------------------
# Stateless solver implementations: (init_state, step) for every family
# ---------------------------------------------------------------------------

# --- B0: Weak SG ---
def b0_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    st = struct.pack('<d', float('inf')) + x0.tobytes() + x0.tobytes()
    return x0, st


def b0_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    f_best = struct.unpack('<d', st[:8])[0]
    x = np.frombuffer(st, dtype='<f8', count=d, offset=8).copy()
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=8 + 8 * d).copy()
    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st
    x_next = project_ball(x - (1.0 / math.sqrt(t)) * g)
    new_st = struct.pack('<d', f_best) + x_next.astype('<f8').tobytes() + x_best.astype('<f8').tobytes()
    return x_next, new_st


# --- B1: r1 strong exact reproduction ---
def b1_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    hdr = struct.pack('<dddI', float('inf'), float('inf'), 0.35, 0) + b'\x00' * 4
    st = hdr + x0.tobytes() + x0.tobytes() + np.zeros(d, dtype='<f4').tobytes()
    return x0, st


def b1_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    f_best, f_prev, h, r = struct.unpack('<dddI', st[:28])
    off = 32
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    g_prev = np.frombuffer(st, dtype='<f4', count=d, offset=off).astype(np.float64); off += 4 * d
    s = np.frombuffer(st, dtype='<f8', count=r, offset=off).copy(); off += 8 * r
    U = np.frombuffer(st, dtype='<f4', count=d * r, offset=off).reshape(d, r).astype(np.float64) if r > 0 else np.zeros((d, 0), dtype=np.float64)
    r_max = max(1, (M_bytes - (32 + 20 * d)) // (4 * d + 8))

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    if t >= 2:
        r_vec = g - g_prev
        Hr = apply_shor_H(U, s, r_vec)
        rHr = float(np.dot(r_vec, Hr))
        if rHr > 1e-22:
            w = math.sqrt(0.75) * (Hr / math.sqrt(rHr))
            c_proj = U.T @ w if U.shape[1] else np.zeros(0, dtype=np.float64)
            w_perp = w - (U @ c_proj if U.shape[1] else 0.0)
            wn = float(np.linalg.norm(w_perp))
            if wn > 1e-13:
                U_aug = np.hstack([U, (w_perp / wn)[:, None]])
                k_cur = U_aug.shape[1]
                M_small = np.zeros((k_cur, k_cur), dtype=np.float64)
                if k_cur > 1:
                    M_small[:-1, :-1] = np.diag(s) + np.outer(c_proj, c_proj)
                    M_small[:-1, -1] = c_proj * wn
                    M_small[-1, :-1] = c_proj * wn
                M_small[-1, -1] = wn * wn
            else:
                U_aug = U
                M_small = np.diag(s) + np.outer(c_proj, c_proj)
            if U_aug.shape[1] > 0:
                evals, evecs = np.linalg.eigh(M_small)
                idx = np.argsort(evals)[::-1]
                evals = np.maximum(evals[idx], 0.0)
                evecs = evecs[:, idx]
                if len(evals) > r_max:
                    s = np.clip(evals[:r_max], 0.0, 1.0 - 1e-6)
                    U = U_aug @ evecs[:, :r_max]
                else:
                    s = np.clip(evals, 0.0, 1.0 - 1e-6)
                    U = U_aug @ evecs
                if U.shape[1] > 1:
                    U, _ = np.linalg.qr(U, mode='reduced')
        h = min(h * 1.20, 1.0) if f < f_prev else max(h * 0.80, 1e-7)

    Hg = apply_shor_H(U, s, g)
    gHg = float(np.dot(g, Hg))
    x_next = project_ball(x - h * (Hg / math.sqrt(gHg))) if gHg > 1e-22 else x
    hdr = struct.pack('<dddI', f_best, float(f), h, int(len(s))) + b'\x00' * 4
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + np.ascontiguousarray(g, dtype='<f4').tobytes()
        + np.ascontiguousarray(s, dtype='<f8').tobytes()
        + np.ascontiguousarray(U, dtype='<f4').tobytes()
    )
    return x_next, new_st


# --- Family 1: Polyak & Variants ---
def f1_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    sub = cfg['sub']
    if sub in ('polyak', 'polyak_cap'):
        return x0, struct.pack('<d', float('inf')) + x0.tobytes() + x0.tobytes()
    if sub == 'polyak_avg':
        return x0, struct.pack('<dd', float('inf'), 0.0) + x0.tobytes() + x0.tobytes() + x0.tobytes()
    if sub == 'polyak_cfm':
        return x0, struct.pack('<d', float('inf')) + x0.tobytes() + x0.tobytes() + x0.tobytes()
    raise ValueError(sub)


def f1_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    sub = cfg['sub']
    if sub in ('polyak', 'polyak_cap'):
        f_best = struct.unpack('<d', st[:8])[0]
        x = np.frombuffer(st, dtype='<f8', count=d, offset=8).copy()
        x_best = np.frombuffer(st, dtype='<f8', count=d, offset=8 + 8 * d).copy()
        if f < f_best:
            f_best = float(f)
            x_best = x.copy()
        if t >= T:
            return x_best, st
        g2 = float(np.dot(g, g))
        if g2 > 1e-24 and f > 0.0:
            eta = float(cfg['gamma']) * f / g2
            if sub == 'polyak_cap':
                eta = min(eta, float(cfg['c_max']) / math.sqrt(g2))
            x_next = project_ball(x - eta * g)
        else:
            x_next = x
        new_st = struct.pack('<d', f_best) + x_next.astype('<f8').tobytes() + x_best.astype('<f8').tobytes()
        return x_next, new_st

    if sub == 'polyak_avg':
        f_best, w_sum = struct.unpack('<dd', st[:16])
        off = 16
        x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
        x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
        x_avg = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy()
        if f < f_best:
            f_best = float(f)
            x_best = x.copy()
        if t >= T:
            return x_best, st
        g2 = float(np.dot(g, g))
        if g2 > 1e-24 and f > 0.0:
            eta = float(cfg['gamma']) * f / g2
            # Step-size weighted average (Polyak 1987; Nedic-Bertsekas 2001), emphasize tail half
            w = eta if t >= T // 3 else 0.0
            if w > 0.0:
                w_new = w_sum + w
                x_avg = (w_sum * x_avg + w * x) / w_new
                w_sum = w_new
            x_next = project_ball(x - eta * g)
        else:
            x_next = x
        if t == T - 1 and w_sum > 0.0:
            # Query averaged point on the final oracle call so we safely take min(F(x_avg), F(x_best))
            x_next = project_ball(x_avg)
        new_st = (
            struct.pack('<dd', f_best, w_sum)
            + x_next.astype('<f8').tobytes()
            + x_best.astype('<f8').tobytes()
            + x_avg.astype('<f8').tobytes()
        )
        return x_next, new_st

    if sub == 'polyak_cfm':
        f_best = struct.unpack('<d', st[:8])[0]
        off = 8
        x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
        x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
        d_prev = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy()
        if f < f_best:
            f_best = float(f)
            x_best = x.copy()
        if t >= T:
            return x_best, st
        if t == 1:
            d_cur = g.copy()
        else:
            dp2 = float(np.dot(d_prev, d_prev))
            gd = float(np.dot(g, d_prev))
            if dp2 > 1e-24 and gd < 0.0:
                beta = -float(cfg['theta']) * gd / dp2
                d_cur = g + beta * d_prev
            else:
                d_cur = g.copy()
        dc2 = float(np.dot(d_cur, d_cur))
        if dc2 > 1e-24 and f > 0.0:
            x_next = project_ball(x - (float(cfg['gamma']) * f / dc2) * d_cur)
        else:
            x_next = x
        new_st = (
            struct.pack('<d', f_best)
            + x_next.astype('<f8').tobytes()
            + x_best.astype('<f8').tobytes()
            + d_cur.astype('<f8').tobytes()
        )
        return x_next, new_st
    raise ValueError(sub)


# --- Family 2: RSG (Yang & Lin 2018) and Dual Averaging (Nesterov 2009) ---
def f2_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    if cfg['sub'] == 'rsg':
        hdr = struct.pack('<dddII', float('inf'), 0.0, 0.0, 0, 0)
        return x0, hdr + x0.tobytes() + x0.tobytes() + x0.tobytes()
    # dual_avg
    hdr = struct.pack('<ddddII', float('inf'), 0.0, 0.0, 0.0, 0, 0)
    return x0, hdr + x0.tobytes() + x0.tobytes() + x0.tobytes() + x0.tobytes() + x0.tobytes()


def f2_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    if cfg['sub'] == 'rsg':
        f_best, f_ep0, g_ep0, ep_step, eval_avg_flag = struct.unpack('<dddII', st[:32])
        off = 32
        x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
        x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
        x_avg = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy()

        if f < f_best:
            f_best = float(f)
            x_best = x.copy()
        if t >= T:
            return x_best, st

        L = int(cfg['epoch_len'])
        step_c = float(cfg['step_c'])
        gn = float(np.linalg.norm(g))

        if eval_avg_flag == 1:
            # Just evaluated epoch average at x; restart from x_best!
            if f <= f_best + 1e-15:
                # x IS x_best: start new epoch immediately using (f, g)
                f_ep0 = max(float(f), 1e-15)
                g_ep0 = max(gn, 1e-12)
                x_avg = x.copy()
                ep_step = 1
                eval_avg_flag = 0
                eta = step_c * f_ep0 / (g_ep0 * math.sqrt(L))
                x_next = project_ball(x - (eta / max(gn, 1e-12)) * g) if gn > 1e-14 else x
            else:
                # Jump back to x_best for next query to start epoch cleanly
                x_next = x_best.copy()
                ep_step = 0
                eval_avg_flag = 0
        elif ep_step == 0:
            # Start of new epoch at x
            f_ep0 = max(float(f), 1e-15)
            g_ep0 = max(gn, 1e-12)
            x_avg = x.copy()
            ep_step = 1
            eta = step_c * f_ep0 / (g_ep0 * math.sqrt(L))
            x_next = project_ball(x - (eta / max(gn, 1e-12)) * g) if gn > 1e-14 else x
        else:
            ep_step += 1
            x_avg = ((ep_step - 1) * x_avg + x) / ep_step
            if ep_step >= L - 1 or t == T - 1:
                x_next = project_ball(x_avg)
                eval_avg_flag = 1
            else:
                eta = step_c * f_ep0 / (g_ep0 * math.sqrt(L))
                x_next = project_ball(x - (eta / max(gn, 1e-12)) * g) if gn > 1e-14 else x

        hdr = struct.pack('<dddII', f_best, f_ep0, g_ep0, ep_step, eval_avg_flag)
        new_st = hdr + x_next.astype('<f8').tobytes() + x_best.astype('<f8').tobytes() + x_avg.astype('<f8').tobytes()
        return x_next, new_st

    # dual_avg (Nesterov 2009: standard or restarted)
    f_best, f_ep0, g_ep0, w_sum, ep_step, eval_avg_flag = struct.unpack('<ddddII', st[:40])
    off = 40
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_ctr = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    s_dual = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_avg = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy()

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    gn = float(np.linalg.norm(g))
    if cfg['mode'] == 'standard':
        lam = 1.0 / max(gn, 1e-12)
        s_dual = s_dual + lam * g
        w_new = w_sum + lam
        x_avg = (w_sum * x_avg + lam * x) / w_new
        w_sum = w_new
        beta_t = float(cfg['beta0']) * math.sqrt(t)
        x_next = project_ball(-s_dual / max(beta_t, 1e-12))
        if t == T - 1:
            x_next = project_ball(x_avg)
    else:
        L = int(cfg['epoch_len'])
        step_c = float(cfg['step_c'])
        if eval_avg_flag == 1:
            if f <= f_best + 1e-15:
                x_ctr = x.copy()
                f_ep0 = max(float(f), 1e-15)
                g_ep0 = max(gn, 1e-12)
                s_dual = g / g_ep0
                x_avg = x.copy()
                ep_step = 1
                eval_avg_flag = 0
                beta = g_ep0 / max(step_c * f_ep0, 1e-15)
                x_next = project_ball(x_ctr - s_dual / max(beta * math.sqrt(ep_step), 1e-12))
            else:
                x_next = x_best.copy()
                ep_step = 0
                eval_avg_flag = 0
        elif ep_step == 0:
            x_ctr = x.copy()
            f_ep0 = max(float(f), 1e-15)
            g_ep0 = max(gn, 1e-12)
            s_dual = g / max(gn, 1e-12)
            x_avg = x.copy()
            ep_step = 1
            beta = g_ep0 / max(step_c * f_ep0, 1e-15)
            x_next = project_ball(x_ctr - s_dual / max(beta * math.sqrt(ep_step), 1e-12))
        else:
            ep_step += 1
            x_avg = ((ep_step - 1) * x_avg + x) / ep_step
            if ep_step >= L - 1 or t == T - 1:
                x_next = project_ball(x_avg)
                eval_avg_flag = 1
            else:
                s_dual = s_dual + g / max(gn, 1e-12)
                beta = g_ep0 / max(step_c * f_ep0, 1e-15)
                x_next = project_ball(x_ctr - s_dual / max(beta * math.sqrt(ep_step), 1e-12))

    hdr = struct.pack('<ddddII', f_best, f_ep0, g_ep0, w_sum, ep_step, eval_avg_flag)
    new_st = (
        hdr
        + x_next.astype('<f8').tobytes()
        + x_best.astype('<f8').tobytes()
        + x_ctr.astype('<f8').tobytes()
        + s_dual.astype('<f8').tobytes()
        + x_avg.astype('<f8').tobytes()
    )
    return x_next, new_st


# --- Family 3: Metric-Polyak Low-Rank Shor ---
def f3_init(d: int, T: int, M_bytes: int, cfg: dict, hdr_pad: int = 0) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    q = cfg['quant']
    hdr = struct.pack('<dII', float('inf'), 0, 0) + b'\x00' * hdr_pad
    st = hdr + x0.tobytes() + x0.tobytes() + pack_vecs(np.zeros((1, d), dtype=np.float64), q)
    return x0, st


def f3_step(
    d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict, hdr_pad: int = 0
) -> tuple[np.ndarray, bytes]:
    q = cfg['quant']
    f_best, r, _ = struct.unpack('<dII', st[:16])
    off = 16 + hdr_pad
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    g_prev_arr, off = unpack_vecs(st, off, 1, d, q)
    g_prev = g_prev_arr[0]
    s = np.frombuffer(st, dtype='<f8', count=r, offset=off).copy(); off += 8 * r
    U_T, off = unpack_vecs(st, off, r, d, q)
    U = U_T.T  # shape (d, r)
    if q == 'int16' and U.shape[1] > 1:
        U, _ = np.linalg.qr(U, mode='reduced')

    fixed = 16 + hdr_pad + 16 * d + bpv(d, q)
    r_max = max(1, (M_bytes - fixed) // (bpv(d, q) + 8))
    if q == 'int16':
        r_max = min(r_max, 48)

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    alpha = float(cfg['alpha'])
    beta2 = 1.0 / (alpha * alpha)
    if t >= 2:
        U, s = update_shor_metric(U, s, g - g_prev, r_max, beta2, cfg['compress'])

    Hg = apply_shor_H(U, s, g)
    gHg = float(np.dot(g, Hg))
    if gHg > 1e-24 and f > 0.0:
        step_vec = (float(cfg['gamma']) * f / gHg) * Hg
        sn = float(np.linalg.norm(step_vec))
        if sn > 4.0:
            step_vec = step_vec * (4.0 / sn)
        x_next = project_ball(x - step_vec)
    else:
        x_next = x

    hdr = struct.pack('<dII', f_best, int(len(s)), 0) + b'\x00' * hdr_pad
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + pack_vecs(g[None, :], q)
        + np.ascontiguousarray(s, dtype='<f8').tobytes()
        + pack_vecs(U.T, q)
    )
    return x_next, new_st


# --- Family 4: LMBM (Haarala, Miettinen, Makela 2004, 2007) ---
def f4_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    q = cfg['quant']
    # hdr: f_best, f_bar, alpha_agg, step_t, gamma0, w_prev (48B) + null_cnt, m_cur (8B) = 56B
    hdr = struct.pack('<ddddddII', float('inf'), float('inf'), 0.0, 1.0, 1.0, 0.0, 0, 0)
    z2 = pack_vecs(np.zeros((2, d), dtype=np.float64), q)
    st = hdr + x0.tobytes() + x0.tobytes() + x0.tobytes() + z2
    return x0, st


def f4_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    q = cfg['quant']
    f_best, f_bar, alpha_agg, step_t, gamma0, w_prev, null_cnt, mc = struct.unpack('<ddddddII', st[:56])
    off = 56
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_bar = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    xis, off = unpack_vecs(st, off, 2, d, q)
    xi_bar, xi_agg = xis[0], xis[1]
    rho = np.frombuffer(st, dtype='<f8', count=mc, offset=off).copy(); off += 8 * mc
    S, off = unpack_vecs(st, off, mc, d, q)
    Y, off = unpack_vecs(st, off, mc, d, q)

    fixed = 56 + 24 * d + 2 * bpv(d, q)
    mc_max = max(1, (M_bytes - fixed) // (2 * bpv(d, q) + 8))
    if q == 'int16':
        mc_max = min(mc_max, 24)

    # Filter any degraded pairs after quantization
    if mc > 0:
        valid = []
        for i in range(mc):
            sy = float(np.dot(S[i], Y[i]))
            sn = float(np.linalg.norm(S[i]))
            yn = float(np.linalg.norm(Y[i]))
            if sy > 1e-12 * sn * yn and sn > 1e-14 and yn > 1e-14:
                valid.append((i, 1.0 / sy))
        if len(valid) < mc:
            if valid:
                idxs = [v[0] for v in valid]
                S = S[idxs]
                Y = Y[idxs]
                rho = np.array([v[1] for v in valid], dtype=np.float64)
            else:
                S = np.zeros((0, d), dtype=np.float64)
                Y = np.zeros((0, d), dtype=np.float64)
                rho = np.zeros(0, dtype=np.float64)

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    use_fstar = bool(cfg['use_fstar_bound'])
    step_mode = cfg['step_mode']

    if t == 1:
        x_bar = x.copy()
        f_bar = float(f)
        xi_bar = g.copy()
        xi_agg = g.copy()
        alpha_agg = 0.0
        g2 = float(np.dot(g, g))
        gamma0 = min(max(f / max(g2, 1e-18), 1e-6), 1e2)
        step_t = 1.0
        null_cnt = 0
    else:
        s_k = x - x_bar
        u_k = g - xi_bar
        su = float(np.dot(s_k, u_k))
        sn = float(np.linalg.norm(s_k))
        un = float(np.linalg.norm(u_k))
        if step_mode == 'armijo_ls':
            serious = f <= f_bar - 0.05 * max(w_prev, 0.0) and f < f_bar
        else:
            serious = f < f_bar

        if serious:
            if su > 1e-11 * sn * un and sn > 1e-14 and un > 1e-14:
                if S.shape[0] >= mc_max:
                    S = np.vstack([S[1:], s_k[None, :]])
                    Y = np.vstack([Y[1:], u_k[None, :]])
                    rho = np.concatenate([rho[1:], [1.0 / su]])
                else:
                    S = np.vstack([S, s_k[None, :]]) if S.shape[0] else s_k[None, :]
                    Y = np.vstack([Y, u_k[None, :]]) if Y.shape[0] else u_k[None, :]
                    rho = np.concatenate([rho, [1.0 / su]])
                gamma0 = min(max(su / (un * un), 1e-6), 1e3)
            x_bar = x.copy()
            f_bar = float(f)
            xi_bar = g.copy()
            xi_agg = g.copy()
            alpha_agg = 0.0
            step_t = 1.0
            null_cnt = 0
        else:
            null_cnt += 1
            # On null steps, keep gamma0 stable (Haarala et al. 2004/2007) while recording curvature if well-conditioned
            if su > 1e-9 * sn * un and sn > 1e-14 and un > 1e-14:
                if S.shape[0] >= mc_max:
                    S = np.vstack([S[1:], s_k[None, :]])
                    Y = np.vstack([Y[1:], u_k[None, :]])
                    rho = np.concatenate([rho[1:], [1.0 / su]])
                else:
                    S = np.vstack([S, s_k[None, :]]) if S.shape[0] else s_k[None, :]
                    Y = np.vstack([Y, u_k[None, :]]) if Y.shape[0] else u_k[None, :]
                    rho = np.concatenate([rho, [1.0 / su]])
            alpha_new = max(0.0, f_bar - f - float(np.dot(g, x_bar - x)))
            # 3-cut bundle aggregation in D_k-metric (Haarala et al. 2004, eq. 15)
            G3 = np.vstack([xi_bar[None, :], g[None, :], xi_agg[None, :]])
            a3 = np.array([0.0, alpha_new, max(0.0, alpha_agg)], dtype=np.float64)
            DG3 = np.vstack([lbfgs_apply(S, Y, rho, gamma0, G3[i])[None, :] for i in range(3)])
            Q3 = G3 @ DG3.T
            if use_fstar:
                # Include free F >= 0 cut: min_{lam >= 0, sum <= 1} 0.5 lam^T Q3 lam - (f_bar - a3)^T lam
                c3 = -(f_bar - a3)
                lam = solve_simplex_qp(Q3, c3, sum_le_one=True)
                lsum = float(np.sum(lam))
                if lsum > 1e-14:
                    lam_n = lam / lsum
                    xi_agg = lam_n @ G3
                    alpha_agg = float(np.dot(lam_n, a3))
                else:
                    xi_agg = g.copy()
                    alpha_agg = alpha_new
            else:
                # Scale Q3 to match proximal penalty when step_t < 1 (Haarala et al. 2004)
                lam = solve_simplex_qp(Q3, a3 / max(step_t, 1e-3), sum_le_one=False)
                xi_agg = lam @ G3
                alpha_agg = float(np.dot(lam, a3))
            if step_mode == 'armijo_ls':
                step_t = max(step_t * 0.7, 1e-4) if null_cnt >= 3 else 1.0

    # Search direction d_k = -D_k xi_agg
    Dxi = lbfgs_apply(S, Y, rho, gamma0, xi_agg)
    q_val = float(np.dot(xi_agg, Dxi))
    if q_val <= 1e-24 or not np.all(np.isfinite(Dxi)):
        # Safeguard fallback to Polyak step on current gradient
        g2 = float(np.dot(g, g))
        x_next = project_ball(x_bar - (f_bar / g2) * g) if g2 > 1e-24 and f_bar > 0 else x_bar
        w_cur = 0.0
    else:
        gap = max(f_bar - alpha_agg, 0.0)
        t_polyak = gap / q_val
        if step_mode == 'direct_polyak':
            t_use = t_polyak
        else:
            t_use = min(step_t, 2.0 * t_polyak) if use_fstar else min(step_t, 2.5 * t_polyak)
        step_vec = t_use * Dxi
        sn = float(np.linalg.norm(step_vec))
        if sn > 2.0:
            step_vec = step_vec * (2.0 / sn)
            t_use = t_use * (2.0 / sn)
        x_next = project_ball(x_bar - step_vec)
        w_cur = t_use * q_val

    hdr = struct.pack('<ddddddII', f_best, f_bar, alpha_agg, step_t, gamma0, w_cur, null_cnt, S.shape[0])
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_bar, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + pack_vecs(np.vstack([xi_bar[None, :], xi_agg[None, :]]), q)
        + np.ascontiguousarray(rho, dtype='<f8').tobytes()
        + pack_vecs(S, q)
        + pack_vecs(Y, q)
    )
    return x_next, new_st


# --- Family 5: Proximal Bundle with Bounded Bundle & Exact Aggregation (Kiwiel 1985/1990) ---
def f5_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    # hdr: f_best, u_prox, v_prev (24B) + null_cnt, m_cur (8B) = 32B
    hdr = struct.pack('<dddII', float('inf'), 1.0, 0.0, 0, 0)
    return x0, hdr + x0.tobytes() + x0.tobytes()


def f5_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    q = cfg['quant']
    f_best, u_prox, v_prev, null_cnt, m_cur = struct.unpack('<dddII', st[:32])
    off = 32
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    c_old = np.frombuffer(st, dtype='<f8', count=m_cur, offset=off).copy(); off += 8 * m_cur
    G_old, off = unpack_vecs(st, off, m_cur, d, q)

    fixed = 32 + 16 * d
    m_max = max(1, (M_bytes - fixed) // (bpv(d, q) + 8))
    if q == 'int16':
        m_max = min(m_max, 48)

    mL = float(cfg['mL'])
    if t == 1:
        f_best = float(f)
        x_best = x.copy()
        g2 = float(np.dot(g, g))
        u_prox = float(cfg['u_init_scale']) * max(g2, 1e-12) / max(f, 1e-12)
        u_prox = min(max(u_prox, 1e-4), 1e8)
        null_cnt = 0
    else:
        if f < f_best:
            decr = f_best - f
            f_best = float(f)
            x_best = x.copy()
            if v_prev > 1e-16 and decr >= mL * v_prev:
                # Kiwiel (1990) safeguarded decrease on strong serious step
                u_int = 2.0 * u_prox * (1.0 - decr / v_prev)
                u_prox = max(u_prox * 0.2, min(u_prox, max(u_int, u_prox * 0.1)))
                if decr >= 0.5 * v_prev:
                    u_prox = max(u_prox * 0.5, 1e-6)
                null_cnt = 0
            else:
                null_cnt += 1
        else:
            null_cnt += 1
            if null_cnt >= 2:
                u_prox = min(u_prox * 2.0, 1e9)
                null_cnt = 0

    if t >= T:
        return x_best, st

    # Repair stored cuts at x so G_old @ x + c_old <= f
    if m_cur > 0:
        c_old = np.minimum(c_old, f - G_old @ x)
    c_new = float(f) - float(np.dot(g, x))
    G_aug = np.vstack([G_old, g[None, :]]) if m_cur > 0 else g[None, :]
    c_aug = np.concatenate([c_old, [c_new]]) if m_cur > 0 else np.array([c_new], dtype=np.float64)

    # Linearization errors at x_best: alpha_j = f_best - (g_j^T x_best + c_j) >= 0
    vals_bar = G_aug @ x_best + c_aug
    # Also repair against f_best
    c_aug = np.minimum(c_aug, f_best - G_aug @ x_best)
    alpha = np.maximum(0.0, f_best - (G_aug @ x_best + c_aug))

    # Dual QP: min_{th >= 0, sum(th) <= 1} 0.5/u * th^T (G G^T) th - (f_best - alpha)^T th
    Q = (G_aug @ G_aug.T) / max(u_prox, 1e-12)
    lin = -(f_best - alpha)
    theta = solve_simplex_qp(Q, lin, sum_le_one=True)
    s_step = -(G_aug.T @ theta) / max(u_prox, 1e-12)

    sn = float(np.linalg.norm(s_step))
    if not np.all(np.isfinite(s_step)) or sn > 2.5:
        # Fallback to single fresh Polyak cut
        g2 = float(np.dot(g, g))
        s_step = -(f / g2) * g if g2 > 1e-24 and f > 0 else np.zeros(d)
        x_next = project_ball(x + s_step)
        p_ref = x_next
        v_cur = max(0.0, f_best - max(0.0, f_best + float(np.dot(g, x_next - x_best))))
    else:
        p_ref = x_best + s_step
        x_next = project_ball(p_ref)
        mod_val = max(0.0, float(np.max(G_aug @ p_ref + c_aug)))
        v_cur = max(0.0, f_best - mod_val)

    G_save, c_save = compress_bundle(G_aug, c_aug, theta, m_max, p_ref, x, f, q, agg='pair_agg', keep_last=True)
    hdr = struct.pack('<dddII', f_best, u_prox, v_cur, null_cnt, G_save.shape[0])
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + np.ascontiguousarray(c_save, dtype='<f8').tobytes()
        + pack_vecs(G_save, q)
    )
    return x_next, new_st


# --- Family 6: Level Bundle (LNN 1995 & Kiwiel 1995) ---
def f6_init(d: int, T: int, M_bytes: int, cfg: dict, hdr_pad: int = 0) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    hdr = struct.pack('<dII', float('inf'), 0, 0) + b'\x00' * hdr_pad
    return x0, hdr + x0.tobytes() + x0.tobytes()


def f6_step(
    d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict, hdr_pad: int = 0
) -> tuple[np.ndarray, bytes]:
    q = cfg['quant']
    f_best, m_cur, _ = struct.unpack('<dII', st[:16])
    off = 16 + hdr_pad
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    c_old = np.frombuffer(st, dtype='<f8', count=m_cur, offset=off).copy(); off += 8 * m_cur
    G_old, off = unpack_vecs(st, off, m_cur, d, q)

    fixed = 16 + hdr_pad + 16 * d
    m_max = max(1, (M_bytes - fixed) // (bpv(d, q) + 8))
    if q == 'int16':
        m_max = min(m_max, 48)

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    # Repair stale cuts against exact oracle value f at x
    if m_cur > 0:
        c_old = np.minimum(c_old, f - G_old @ x)
    c_new = float(f) - float(np.dot(g, x))
    G_aug = np.vstack([G_old, g[None, :]]) if m_cur > 0 else g[None, :]
    c_aug = np.concatenate([c_old, [c_new]]) if m_cur > 0 else np.array([c_new], dtype=np.float64)

    x_ref = x_best if cfg['ref_mode'] == 'x_best' else x
    lam = float(cfg['lam'])
    gamma = float(cfg['gamma'])
    ell = lam * f_best
    max_s = 1.0 + float(np.linalg.norm(x_ref)) + 1e-4

    # Solve Euclidean projection onto L_t = {z : G z + c <= ell}, with feasibility fallback
    G_use, c_use = G_aug, c_aug
    mu_use = np.zeros(G_aug.shape[0], dtype=np.float64)
    s_step = np.zeros(d, dtype=np.float64)
    for _attempt in range(4):
        b = G_use @ x_ref + c_use - ell
        Q = G_use @ G_use.T
        mu = solve_nnls_qp(Q, b)
        s = -(G_use.T @ mu)
        sn = float(np.linalg.norm(s))
        if np.all(np.isfinite(s)) and sn <= max_s:
            mu_use = mu
            s_step = s
            break
        # Drop oldest half of stale cuts if quantization induced polyhedron infeasibility
        k_u = G_use.shape[0]
        if k_u <= 1:
            g2 = float(np.dot(g, g))
            s_step = -((1.0 - lam) * f / g2) * g if g2 > 1e-24 and f > 0 else np.zeros(d)
            mu_use = np.array([max(0.0, (1.0 - lam) * f / max(g2, 1e-24))])
            break
        keep_n = max(1, k_u // 2)
        G_use = G_use[-keep_n:]
        c_use = c_use[-keep_n:]

    if float(np.linalg.norm(s_step)) < 1e-15 and f_best > 1e-15:
        g2 = float(np.dot(g, g))
        if g2 > 1e-24:
            x_next = project_ball(x - ((1.0 - lam) * f / g2) * g)
            p_ref = x_next
        else:
            x_next = x_ref
            p_ref = x_ref
    else:
        p_ref = x_ref + s_step
        x_next = project_ball(x_ref + gamma * s_step)

    G_save, c_save = compress_bundle(
        G_use, c_use, mu_use, m_max, p_ref, x, f, q, agg=cfg.get('agg', 'pair_agg'), keep_last=True
    )
    hdr = struct.pack('<dII', f_best, G_save.shape[0], 0) + b'\x00' * hdr_pad
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + np.ascontiguousarray(c_save, dtype='<f8').tobytes()
        + pack_vecs(G_save, q)
    )
    return x_next, new_st


# --- Family 7A: Shor-Metric Level Bundle (Kiwiel 1995 §4; Shor 1985 + LNN 1995) ---
def f7a_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    hdr = struct.pack('<dII', float('inf'), 0, 0)
    return x0, hdr + x0.tobytes() + x0.tobytes()


def f7a_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    q = cfg['quant']
    f_best, r_cur, m_cur = struct.unpack('<dII', st[:16])
    off = 16
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    s = np.frombuffer(st, dtype='<f8', count=r_cur, offset=off).copy(); off += 8 * r_cur
    U_T, off = unpack_vecs(st, off, r_cur, d, q)
    U = U_T.T
    if q == 'int16' and U.shape[1] > 1:
        U, _ = np.linalg.qr(U, mode='reduced')
    c_old = np.frombuffer(st, dtype='<f8', count=m_cur, offset=off).copy(); off += 8 * m_cur
    G_old, off = unpack_vecs(st, off, m_cur, d, q)

    fixed = 16 + 16 * d
    n_tot = max(4, (M_bytes - fixed) // (bpv(d, q) + 8))
    if q == 'int16':
        n_tot = min(n_tot, 48)
    r_max = max(2, min(n_tot - 2, int(round(float(cfg['rho_r']) * n_tot))))
    m_max = n_tot - r_max

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    # Update Shor metric using g_prev = G_old[-1] (zero extra memory!)
    if t >= 2 and m_cur > 0:
        alpha = float(cfg.get('alpha', 2.0))
        U, s = update_shor_metric(U, s, g - G_old[-1], r_max, 1.0 / (alpha * alpha), cfg['compress'])

    if m_cur > 0:
        c_old = np.minimum(c_old, f - G_old @ x)
    c_new = float(f) - float(np.dot(g, x))
    G_aug = np.vstack([G_old, g[None, :]]) if m_cur > 0 else g[None, :]
    c_aug = np.concatenate([c_old, [c_new]]) if m_cur > 0 else np.array([c_new], dtype=np.float64)

    x_ref = x_best if cfg['ref_mode'] == 'x_best' else x
    lam = float(cfg['lam'])
    gamma = float(cfg['gamma'])
    ell = lam * f_best

    # Solve H_t^{-1}-metric level projection: min_{mu >= 0} 0.5 mu^T (G H G^T) mu - b^T mu
    G_use, c_use = G_aug, c_aug
    mu_use = np.zeros(G_aug.shape[0], dtype=np.float64)
    s_step = np.zeros(d, dtype=np.float64)
    for _attempt in range(4):
        b = G_use @ x_ref + c_use - ell
        if U.shape[1] > 0:
            GU = G_use @ U
            Q = G_use @ G_use.T - (GU * s[None, :]) @ GU.T
        else:
            Q = G_use @ G_use.T
        mu = solve_nnls_qp(Q, b)
        gt_mu = G_use.T @ mu
        step_v = -apply_shor_H(U, s, gt_mu)
        sn = float(np.linalg.norm(step_v))
        if np.all(np.isfinite(step_v)) and sn <= 6.0:
            mu_use = mu
            s_step = step_v
            break
        k_u = G_use.shape[0]
        if k_u <= 1:
            Hg = apply_shor_H(U, s, g)
            gHg = float(np.dot(g, Hg))
            s_step = -((1.0 - lam) * f / gHg) * Hg if gHg > 1e-24 and f > 0 else np.zeros(d)
            mu_use = np.array([max(0.0, (1.0 - lam) * f / max(gHg, 1e-24))])
            break
        keep_n = max(1, k_u // 2)
        G_use = G_use[-keep_n:]
        c_use = c_use[-keep_n:]

    if float(np.linalg.norm(s_step)) < 1e-15 and f_best > 1e-15:
        Hg = apply_shor_H(U, s, g)
        gHg = float(np.dot(g, Hg))
        if gHg > 1e-24:
            x_next = project_ball(x - ((1.0 - lam) * f / gHg) * Hg)
            p_ref = x_next
        else:
            x_next = x_ref
            p_ref = x_ref
    else:
        p_ref = x_ref + s_step
        x_next = project_ball(x_ref + gamma * s_step)

    G_save, c_save = compress_bundle(G_use, c_use, mu_use, m_max, p_ref, x, f, q, agg='pair_agg', keep_last=True)
    hdr = struct.pack('<dII', f_best, int(len(s)), G_save.shape[0])
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + np.ascontiguousarray(s, dtype='<f8').tobytes()
        + pack_vecs(U.T, q)
        + np.ascontiguousarray(c_save, dtype='<f8').tobytes()
        + pack_vecs(G_save, q)
    )
    return x_next, new_st


# --- Family 7B: L-BFGS-Metric Level Bundle (Lemarechal-Sagastizabal 1997; Luksan-Vlcek 1999) ---
def f7b_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    q = cfg['quant']
    hdr = struct.pack('<ddII', float('inf'), 1.0, 0, 0)
    st = hdr + x0.tobytes() + x0.tobytes() + pack_vecs(x0[None, :], q)
    return x0, st


def f7b_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    q = cfg['quant']
    f_best, gamma0, mc, m_cur = struct.unpack('<ddII', st[:24])
    off = 24
    x = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(st, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_prev_arr, off = unpack_vecs(st, off, 1, d, q)
    x_prev = x_prev_arr[0]
    rho = np.frombuffer(st, dtype='<f8', count=mc, offset=off).copy(); off += 8 * mc
    S, off = unpack_vecs(st, off, mc, d, q)
    Y, off = unpack_vecs(st, off, mc, d, q)
    c_old = np.frombuffer(st, dtype='<f8', count=m_cur, offset=off).copy(); off += 8 * m_cur
    G_old, off = unpack_vecs(st, off, m_cur, d, q)

    fixed = 24 + 16 * d + bpv(d, q)
    rem = M_bytes - fixed
    mc_max = max(1, int((0.40 * rem) // (2 * bpv(d, q) + 8)))
    if q == 'int16':
        mc_max = min(mc_max, 10)
    m_max = max(2, (rem - mc_max * (2 * bpv(d, q) + 8)) // (bpv(d, q) + 8))
    if q == 'int16':
        m_max = min(m_max, max(2, 48 - 2 * mc_max))

    # Filter degraded L-BFGS pairs
    if mc > 0:
        valid = []
        for i in range(mc):
            sy = float(np.dot(S[i], Y[i]))
            sn = float(np.linalg.norm(S[i]))
            yn = float(np.linalg.norm(Y[i]))
            if sy > 1e-12 * sn * yn and sn > 1e-14 and yn > 1e-14:
                valid.append((i, 1.0 / sy))
        if len(valid) < mc:
            if valid:
                idxs = [v[0] for v in valid]
                S = S[idxs]; Y = Y[idxs]
                rho = np.array([v[1] for v in valid], dtype=np.float64)
            else:
                S = np.zeros((0, d), dtype=np.float64)
                Y = np.zeros((0, d), dtype=np.float64)
                rho = np.zeros(0, dtype=np.float64)

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, st

    if t >= 2 and m_cur > 0:
        s_k = x - x_prev
        y_k = g - G_old[-1]
        sy = float(np.dot(s_k, y_k))
        sn = float(np.linalg.norm(s_k))
        yn = float(np.linalg.norm(y_k))
        if sy > 1e-10 * sn * yn and sn > 1e-14 and yn > 1e-14:
            if S.shape[0] >= mc_max:
                S = np.vstack([S[1:], s_k[None, :]])
                Y = np.vstack([Y[1:], y_k[None, :]])
                rho = np.concatenate([rho[1:], [1.0 / sy]])
            else:
                S = np.vstack([S, s_k[None, :]]) if S.shape[0] else s_k[None, :]
                Y = np.vstack([Y, y_k[None, :]]) if Y.shape[0] else y_k[None, :]
                rho = np.concatenate([rho, [1.0 / sy]])
            gamma0 = min(max(sy / (yn * yn), 1e-6), 1e4)

    if m_cur > 0:
        c_old = np.minimum(c_old, f - G_old @ x)
    c_new = float(f) - float(np.dot(g, x))
    G_aug = np.vstack([G_old, g[None, :]]) if m_cur > 0 else g[None, :]
    c_aug = np.concatenate([c_old, [c_new]]) if m_cur > 0 else np.array([c_new], dtype=np.float64)

    x_ref = x_best
    G_use, c_use = G_aug, c_aug
    mu_use = np.zeros(G_aug.shape[0], dtype=np.float64)
    s_step = np.zeros(d, dtype=np.float64)
    for _attempt in range(4):
        b = G_use @ x_ref + c_use
        HG = np.vstack([lbfgs_apply(S, Y, rho, gamma0, G_use[i])[None, :] for i in range(G_use.shape[0])])
        Q = G_use @ HG.T
        mu = solve_nnls_qp(Q, b)
        step_v = -(HG.T @ mu)
        sn = float(np.linalg.norm(step_v))
        if np.all(np.isfinite(step_v)) and sn <= 6.0:
            mu_use = mu
            s_step = step_v
            break
        k_u = G_use.shape[0]
        if k_u <= 1:
            g2 = float(np.dot(g, g))
            s_step = -(f / g2) * g if g2 > 1e-24 and f > 0 else np.zeros(d)
            mu_use = np.array([max(0.0, f / max(g2, 1e-24))])
            break
        keep_n = max(1, k_u // 2)
        G_use = G_use[-keep_n:]
        c_use = c_use[-keep_n:]

    if float(np.linalg.norm(s_step)) < 1e-15 and f_best > 1e-15:
        g2 = float(np.dot(g, g))
        x_next = project_ball(x - (f / g2) * g) if g2 > 1e-24 else x_ref
        p_ref = x_next
    else:
        p_ref = x_ref + s_step
        x_next = project_ball(p_ref)

    G_save, c_save = compress_bundle(G_use, c_use, mu_use, m_max, p_ref, x, f, q, agg='pair_agg', keep_last=True)
    hdr = struct.pack('<ddII', f_best, gamma0, S.shape[0], G_save.shape[0])
    new_st = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + pack_vecs(x[None, :], q)
        + np.ascontiguousarray(rho, dtype='<f8').tobytes()
        + pack_vecs(S, q)
        + pack_vecs(Y, q)
        + np.ascontiguousarray(c_save, dtype='<f8').tobytes()
        + pack_vecs(G_save, q)
    )
    return x_next, new_st


# --- Family 8: Two-Phase Fixed-Split Combinations (Shor <-> Level Bundle) ---
def f8_init(d: int, T: int, M_bytes: int, cfg: dict) -> tuple[np.ndarray, bytes]:
    p1_cfg = cfg['phase1']
    if p1_cfg['family'] == 'F3_mp_shor':
        x0, inner = f3_init(d, T, M_bytes - 4, p1_cfg, hdr_pad=0)
    else:
        x0, inner = f6_init(d, T, M_bytes - 4, p1_cfg, hdr_pad=0)
    return x0, struct.pack('<I', 0) + inner


def f8_step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, st: bytes, cfg: dict) -> tuple[np.ndarray, bytes]:
    phase = struct.unpack('<I', st[:4])[0]
    inner = st[4:]
    t_sw = max(2, min(T - 2, int(round(float(cfg['p_split']) * T))))
    p1_cfg = cfg['phase1']
    p2_cfg = cfg['phase2']

    if phase == 0:
        if t < t_sw:
            if p1_cfg['family'] == 'F3_mp_shor':
                x_next, new_inner = f3_step(d, T, M_bytes - 4, t, f, g, inner, p1_cfg, hdr_pad=0)
            else:
                x_next, new_inner = f6_step(d, T, M_bytes - 4, t, f, g, inner, p1_cfg, hdr_pad=0)
            return x_next, struct.pack('<I', 0) + new_inner
        else:
            # Transition step t == t_sw: extract updated (f_best, x_best) from Phase 1 and warm-start Phase 2 at x_best
            f_best_p1 = struct.unpack('<d', inner[:8])[0]
            x_cur = np.frombuffer(inner, dtype='<f8', count=d, offset=16).copy()
            x_best = np.frombuffer(inner, dtype='<f8', count=d, offset=16 + 8 * d).copy()
            if f < f_best_p1:
                f_best_p1 = float(f)
                x_best = x_cur.copy()
            if t >= T:
                return x_best, st
            q2 = p2_cfg['quant']
            if p2_cfg['family'] == 'F3_mp_shor':
                hdr2 = struct.pack('<dII', f_best_p1, 0, 0)
                inner2 = (
                    hdr2
                    + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
                    + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
                    + pack_vecs(np.zeros((1, d), dtype=np.float64), q2)
                )
            else:
                hdr2 = struct.pack('<dII', f_best_p1, 0, 0)
                inner2 = (
                    hdr2
                    + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
                    + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
                )
            return x_best, struct.pack('<I', 1) + inner2
    else:
        t_loc = t - t_sw
        T_loc = T - t_sw
        if p2_cfg['family'] == 'F3_mp_shor':
            x_next, new_inner = f3_step(d, T_loc, M_bytes - 4, t_loc, f, g, inner, p2_cfg, hdr_pad=0)
        else:
            x_next, new_inner = f6_step(d, T_loc, M_bytes - 4, t_loc, f, g, inner, p2_cfg, hdr_pad=0)
        return x_next, struct.pack('<I', 1) + new_inner


# ---------------------------------------------------------------------------
# Dispatcher & strict stateless evaluator (mirrors mco_runner.py byte-for-byte)
# ---------------------------------------------------------------------------

DISPATCH = {
    'B0_weak_sg': (b0_init, b0_step),
    'B1_r1_strong': (b1_init, b1_step),
    'F1_polyak': (f1_init, f1_step),
    'F2_rsg_da': (f2_init, f2_step),
    'F3_mp_shor': (f3_init, f3_step),
    'F4_lmbm': (f4_init, f4_step),
    'F5_prox_bundle': (f5_init, f5_step),
    'F6_level': (f6_init, f6_step),
    'F7a_vm_shor_level': (f7a_init, f7a_step),
    'F7b_vm_lbfgs_level': (f7b_init, f7b_step),
    'F8_two_phase': (f8_init, f8_step),
}


def run_stateless_instance(inst: ConvexInstance, T: int, M_bytes: int, cfg: dict) -> tuple[bool, float, int, str | None]:
    d = inst.d
    init_fn, step_fn = DISPATCH[cfg['family']]
    max_sb = 0
    try:
        x_cur, state = init_fn(d, T, M_bytes, cfg)
        if not isinstance(state, (bytes, bytearray)):
            return False, ERROR_CAP, 0, 'init state not bytes'
        sb = len(state)
        if sb > M_bytes:
            return False, ERROR_CAP, sb, f'init state {sb} > {M_bytes}'
        max_sb = sb
        x_cur = np.asarray(x_cur, dtype=np.float64)
        if x_cur.shape != (d,) or not np.all(np.isfinite(x_cur)) or float(np.linalg.norm(x_cur)) > 1.0 + 1e-6:
            return False, ERROR_CAP, max_sb, 'invalid x_1'
        x_cur = project_ball(x_cur)

        for t in range(1, T + 1):
            f_val, g_vec = inst.oracle(x_cur)
            x_next, state = step_fn(d, T, M_bytes, t, float(f_val), g_vec, state, cfg)
            if not isinstance(state, (bytes, bytearray)):
                return False, ERROR_CAP, max_sb, f't={t} state not bytes'
            sb = len(state)
            if sb > M_bytes:
                return False, ERROR_CAP, sb, f't={t} state {sb} > {M_bytes}'
            if sb > max_sb:
                max_sb = sb
            x_next = np.asarray(x_next, dtype=np.float64)
            if x_next.shape != (d,) or not np.all(np.isfinite(x_next)) or float(np.linalg.norm(x_next)) > 1.0 + 1e-6:
                return False, ERROR_CAP, max_sb, f't={t} invalid x'
            x_cur = project_ball(x_next)

        f_hat, _ = inst.oracle(x_cur)
        return True, log10_subopt(float(f_hat), inst.f_init), max_sb, None
    except BaseException as exc:
        return False, ERROR_CAP, max_sb, f'{type(exc).__name__}: {exc}'


# ---------------------------------------------------------------------------
# Pre-registered candidate grid (exact match to SELECTION.md)
# ---------------------------------------------------------------------------

def build_grid() -> list[dict]:
    grid: list[dict] = []

    # Baselines (B0 weak benchmark; B1 r1 strong included in candidate pool)
    grid.append({'id': 'B0_weak_sg', 'family': 'B0_weak_sg'})
    grid.append({'id': 'B1_r1_strong', 'family': 'B1_r1_strong'})

    # Family 1: Polyak & Variants (10)
    for gamma in (0.8, 1.0, 1.4, 1.8):
        grid.append({'id': f'F1a_polyak_g{gamma}', 'family': 'F1_polyak', 'sub': 'polyak', 'gamma': gamma})
    for gamma in (1.0, 1.4):
        grid.append({'id': f'F1b_polyak_avg_g{gamma}', 'family': 'F1_polyak', 'sub': 'polyak_avg', 'gamma': gamma})
    grid.append({'id': 'F1c_polyak_cap_g1.2_c0.3', 'family': 'F1_polyak', 'sub': 'polyak_cap', 'gamma': 1.2, 'c_max': 0.30})
    for theta, gamma in ((1.0, 1.0), (1.5, 1.0), (1.5, 1.5)):
        grid.append({'id': f'F1d_cfm_th{theta}_g{gamma}', 'family': 'F1_polyak', 'sub': 'polyak_cfm', 'theta': theta, 'gamma': gamma})

    # Family 2: RSG & Dual Averaging (6)
    for ep, c in ((15, 0.8), (25, 1.0), (40, 1.2)):
        grid.append({'id': f'F2a_rsg_L{ep}_c{c}', 'family': 'F2_rsg_da', 'sub': 'rsg', 'epoch_len': ep, 'step_c': c})
    grid.append({'id': 'F2b_da_std_b1.0', 'family': 'F2_rsg_da', 'sub': 'dual_avg', 'mode': 'standard', 'beta0': 1.0})
    for ep, c in ((20, 1.0), (40, 1.5)):
        grid.append({'id': f'F2b_da_rst_L{ep}_c{c}', 'family': 'F2_rsg_da', 'sub': 'dual_avg', 'mode': 'restarted', 'epoch_len': ep, 'step_c': c})

    # Family 3: Metric-Polyak Low-Rank Shor (18)
    for q in ('float32', 'int16'):
        for comp in ('trunc', 'fd'):
            for alpha in (1.6, 2.0):
                for gamma in (1.0, 1.4):
                    grid.append({
                        'id': f'F3_mpshor_{q}_{comp}_a{alpha}_g{gamma}',
                        'family': 'F3_mp_shor', 'quant': q, 'compress': comp, 'alpha': alpha, 'gamma': gamma,
                    })
    for gamma in (1.0, 1.4):
        grid.append({
            'id': f'F3_mpshor_float32_fd_a1.35_g{gamma}',
            'family': 'F3_mp_shor', 'quant': 'float32', 'compress': 'fd', 'alpha': 1.35, 'gamma': gamma,
        })

    # Family 4: LMBM (8)
    for q in ('float32', 'int16'):
        for use_fs in (False, True):
            for sm in ('armijo_ls', 'direct_polyak'):
                grid.append({
                    'id': f'F4_lmbm_{q}_fs{int(use_fs)}_{sm}',
                    'family': 'F4_lmbm', 'quant': q, 'use_fstar_bound': use_fs, 'step_mode': sm,
                })

    # Family 5: Proximal Bundle (8)
    for q in ('float32', 'int16'):
        for mL in (0.05, 0.20):
            for us in (0.5, 1.5):
                grid.append({
                    'id': f'F5_proxb_{q}_mL{mL}_u{us}',
                    'family': 'F5_prox_bundle', 'quant': q, 'mL': mL, 'u_init_scale': us,
                })

    # Family 6: Level Bundle (22)
    for lam in (0.0, 0.15, 0.35):
        for gamma in (1.0, 1.35, 1.65):
            grid.append({
                'id': f'F6a_lvl_f32_l{lam}_g{gamma}',
                'family': 'F6_level', 'ref_mode': 'x_t', 'quant': 'float32',
                'lam': lam, 'gamma': gamma, 'agg': 'pair_agg',
            })
    for lam in (0.0, 0.15, 0.35):
        for gamma in (1.0, 1.35):
            grid.append({
                'id': f'F6a_lvl_i16_l{lam}_g{gamma}',
                'family': 'F6_level', 'ref_mode': 'x_t', 'quant': 'int16',
                'lam': lam, 'gamma': gamma, 'agg': 'pair_agg',
            })
    for gamma in (1.0, 1.35):
        grid.append({
            'id': f'F6a_lvl_f64_l0.0_g{gamma}',
            'family': 'F6_level', 'ref_mode': 'x_t', 'quant': 'float64',
            'lam': 0.0, 'gamma': gamma, 'agg': 'pair_agg',
        })
    grid.append({
        'id': 'F6a_lvl_f32_fullagg_l0.0_g1.35',
        'family': 'F6_level', 'ref_mode': 'x_t', 'quant': 'float32',
        'lam': 0.0, 'gamma': 1.35, 'agg': 'full_agg',
    })
    for q in ('float32', 'int16'):
        for lam in (0.0, 0.25):
            grid.append({
                'id': f'F6b_plvl_{q}_l{lam}',
                'family': 'F6_level', 'ref_mode': 'x_best', 'quant': q,
                'lam': lam, 'gamma': 1.0, 'agg': 'pair_agg',
            })

    # Family 7: Variable-Metric Level Bundle (22)
    for q in ('float32', 'int16'):
        for comp in ('trunc', 'fd'):
            for rho_r in (0.35, 0.50):
                for gamma in (1.0, 1.35):
                    grid.append({
                        'id': f'F7a_vmshor_{q}_{comp}_r{rho_r}_g{gamma}',
                        'family': 'F7a_vm_shor_level', 'quant': q, 'compress': comp,
                        'rho_r': rho_r, 'gamma': gamma, 'alpha': 2.0, 'lam': 0.0, 'ref_mode': 'x_t',
                    })
    for q in ('float32', 'int16'):
        grid.append({
            'id': f'F7a_vmshor_xbest_{q}_fd_r0.45',
            'family': 'F7a_vm_shor_level', 'quant': q, 'compress': 'fd',
            'rho_r': 0.45, 'gamma': 1.0, 'alpha': 2.0, 'lam': 0.0, 'ref_mode': 'x_best',
        })
    for q in ('float32', 'int16'):
        grid.append({
            'id': f'F7a_vmshor_damp_{q}_fd_r0.40_l0.15',
            'family': 'F7a_vm_shor_level', 'quant': q, 'compress': 'fd',
            'rho_r': 0.40, 'gamma': 1.35, 'alpha': 2.0, 'lam': 0.15, 'ref_mode': 'x_t',
        })
    for q in ('float32', 'int16'):
        grid.append({
            'id': f'F7b_vmlbfgs_{q}',
            'family': 'F7b_vm_lbfgs_level', 'quant': q,
        })

    # Family 8: Two-Phase Fixed-Split Combinations (6)
    for q, p in (('float32', 0.35), ('float32', 0.50), ('int16', 0.45)):
        grid.append({
            'id': f'F8a_shor2lvl_{q}_p{p}',
            'family': 'F8_two_phase', 'p_split': p,
            'phase1': {'family': 'F3_mp_shor', 'quant': q, 'compress': 'fd', 'alpha': 2.0, 'gamma': 1.0},
            'phase2': {'family': 'F6_level', 'ref_mode': 'x_t', 'quant': q, 'lam': 0.0, 'gamma': 1.35, 'agg': 'pair_agg'},
        })
    for q, p in (('float32', 0.50), ('float32', 0.65), ('int16', 0.55)):
        grid.append({
            'id': f'F8b_lvl2shor_{q}_p{p}',
            'family': 'F8_two_phase', 'p_split': p,
            'phase1': {'family': 'F6_level', 'ref_mode': 'x_t', 'quant': q, 'lam': 0.0, 'gamma': 1.35, 'agg': 'pair_agg'},
            'phase2': {'family': 'F3_mp_shor', 'quant': q, 'compress': 'trunc', 'alpha': 2.0, 'gamma': 1.0},
        })

    assert len(grid) == 102, f'Expected 102 configs (1 weak + 101 candidates), got {len(grid)}'
    return grid


# ---------------------------------------------------------------------------
# Worker pool & aggregation
# ---------------------------------------------------------------------------

_INSTS: list[tuple[dict, ConvexInstance]] = []


def _init_worker(specs: list[dict]) -> None:
    global _INSTS
    _INSTS = [(sp, ConvexInstance(sp)) for sp in specs]


def _eval_cfg(cfg: dict) -> dict:
    t0 = time.perf_counter()
    cell = defaultdict(list)
    pub = defaultdict(list)
    sam = defaultdict(list)
    max_s = 0.0
    n_fail = 0
    fail_msgs = []
    max_byte_ratio = 0.0

    for sp, inst in _INSTS:
        ts = time.perf_counter()
        ok, err, sb, msg = run_stateless_instance(inst, int(sp['T']), int(sp['M_bytes']), cfg)
        dt = time.perf_counter() - ts
        if dt > max_s:
            max_s = dt
        ratio = sb / float(sp['M_bytes'])
        if ratio > max_byte_ratio:
            max_byte_ratio = ratio
        if not ok:
            n_fail += 1
            if len(fail_msgs) < 3:
                fail_msgs.append(f"{sp['id']}: {msg}")
        cell[(sp['family'], sp['regime'])].append(err)
        if sp['split'] == 'public':
            pub[(sp['family'], sp['regime'])].append(err)
        else:
            sam[(sp['family'], sp['regime'])].append(err)

    fams = {}
    for f in FAMILIES:
        rt = float(np.mean(cell[(f, 'tight')]))
        rm = float(np.mean(cell[(f, 'subquadratic')]))
        fams[f] = {'tight': rt, 'subquadratic': rm, 'mean': 0.5 * (rt + rm)}
    e60 = float(np.mean([fams[f]['mean'] for f in FAMILIES]))
    epub = float(np.mean([0.5 * (np.mean(pub[(f, 'tight')]) + np.mean(pub[(f, 'subquadratic')])) for f in FAMILIES]))
    esam = float(np.mean([0.5 * (np.mean(sam[(f, 'tight')]) + np.mean(sam[(f, 'subquadratic')])) for f in FAMILIES]))
    return {
        'id': cfg['id'],
        'cfg': cfg,
        'E_60': e60,
        'E_pub48': epub,
        'E_sam12': esam,
        'tight': float(np.mean([fams[f]['tight'] for f in FAMILIES])),
        'subquadratic': float(np.mean([fams[f]['subquadratic'] for f in FAMILIES])),
        'families': fams,
        'failures': n_fail,
        'fail_msgs': fail_msgs,
        'max_byte_ratio': round(max_byte_ratio, 4),
        'max_case_s': round(max_s, 3),
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def run_self_test() -> None:
    """Fast synthetic unit test (does NOT touch any benchmark instances) checking every config for zero failures."""
    class TinyToy:
        def __init__(self, d: int):
            self.d = d
            rng = np.random.default_rng(12345)
            self.x_star = rng.standard_normal(d)
            self.x_star = 0.7 * self.x_star / np.linalg.norm(self.x_star)
            self.w = np.geomspace(1.0, 0.05, d)
            self.w /= np.linalg.norm(self.w)
            self.f_init, _ = self.oracle(np.zeros(d))

        def oracle(self, x: np.ndarray) -> tuple[float, np.ndarray]:
            u = x - self.x_star
            f = 0.5 * float(np.sum(self.w * (u ** 2))) + 0.2 * float(np.sum(self.w * np.abs(u)))
            g = self.w * u + 0.2 * self.w * np.sign(u)
            return f, g

    grid = build_grid()
    toy = TinyToy(64)
    for cfg in grid:
        for M in (64 * 64, 96 * 64):
            ok, err, sb, msg = run_stateless_instance(toy, 40, M, cfg)
            assert ok, f"Self-test FAILED for {cfg['id']} M={M}: {msg}"
            assert sb <= M, f"Self-test BYTE OVERFLOW for {cfg['id']}: {sb} > {M}"
    print(f'Self-test PASSED for all {len(grid)} configs across both tight & subquadratic budgets!', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=2, help='Worker processes (<= 2 inside grade lease)')
    ap.add_argument('--self-test', action='store_true', help='Run synthetic unit test only (no benchmark data)')
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    data_dir = ROOT / 'tasks/memory-convex-opt/versions/v2/data'
    specs = (
        json.loads((data_dir / 'samples/instances.json').read_text())['instances']
        + json.loads((data_dir / 'public/instances.json').read_text())['instances']
    )
    assert len(specs) == 60, len(specs)

    grid = build_grid()
    workers = max(1, min(args.workers, 2))
    t0 = time.perf_counter()
    print(f'Sweeping {len(grid)} configs across 60 v2 public instances ({workers} workers)...', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(specs,)) as pool:
        for idx, res in enumerate(pool.map(_eval_cfg, grid), 1):
            results.append(res)
            print(
                f"[{idx:3d}/{len(grid)}] {res['id']:38s} | E60={res['E_60']:.4f} "
                f"(tight={res['tight']:.4f}, subq={res['subquadratic']:.4f}, pub48={res['E_pub48']:.4f}) "
                f"| fail={res['failures']} max={res['max_case_s']:.2f}s ({res['wall_s']:.1f}s)",
                flush=True,
            )

    weak = next(r for r in results if r['id'] == 'B0_weak_sg')
    r1 = next(r for r in results if r['id'] == 'B1_r1_strong')
    candidates = [r for r in results if r['id'] != 'B0_weak_sg']
    valid = [r for r in candidates if r['failures'] == 0 and r['max_case_s'] <= 15.0]
    ranked = sorted(candidates, key=lambda r: (r['failures'] > 0, r['E_60']))
    ranked_valid = sorted(valid, key=lambda r: r['E_60'])

    # Pre-registered regime-switched meta-candidate R_regime_best
    best_tight = min(valid, key=lambda r: r['tight'])
    best_subq = min(valid, key=lambda r: r['subquadratic'])
    regime_fams = {}
    for f in FAMILIES:
        rt = best_tight['families'][f]['tight']
        rm = best_subq['families'][f]['subquadratic']
        regime_fams[f] = {'tight': rt, 'subquadratic': rm, 'mean': 0.5 * (rt + rm)}
    regime_e60 = 0.5 * (best_tight['tight'] + best_subq['subquadratic'])
    regime_best = {
        'id': 'R_regime_best',
        'tight_cfg_id': best_tight['id'],
        'subq_cfg_id': best_subq['id'],
        'E_60': regime_e60,
        'tight': best_tight['tight'],
        'subquadratic': best_subq['subquadratic'],
        'families': regime_fams,
        'failures': 0,
        'max_case_s': max(best_tight['max_case_s'], best_subq['max_case_s']),
        'beats_uniform_by': ranked_valid[0]['E_60'] - regime_e60 if ranked_valid else 0.0,
    }

    print(f'\nDone in {time.perf_counter() - t0:.1f}s.')
    print(f"Weak SG (0 pt): E_60={weak['E_60']:.4f} (pub48={weak['E_pub48']:.4f}, tight={weak['tight']:.4f}, subq={weak['subquadratic']:.4f})")
    print(f"r1 Strong     : E_60={r1['E_60']:.4f} (pub48={r1['E_pub48']:.4f}, tight={r1['tight']:.4f}, subq={r1['subquadratic']:.4f})")
    print('\nTop 20 strong human candidates (all valid):')
    for i, r in enumerate(ranked_valid[:20], 1):
        print(
            f"  {i:2d}. E_60={r['E_60']:.4f} (pub48={r['E_pub48']:.4f}, tight={r['tight']:.4f}, subq={r['subquadratic']:.4f}, "
            f"max={r['max_case_s']:.2f}s) | {r['id']}"
        )

    print('\nBest per method family:')
    for fam in ('B1_r1_strong', 'F1_polyak', 'F2_rsg_da', 'F3_mp_shor', 'F4_lmbm', 'F5_prox_bundle', 'F6_level', 'F7a_vm_shor_level', 'F7b_vm_lbfgs_level', 'F8_two_phase'):
        sub_r = [r for r in ranked_valid if r['cfg']['family'] == fam]
        if sub_r:
            b = sub_r[0]
            print(f"  {fam:18s}: E_60={b['E_60']:.4f} (tight={b['tight']:.4f}, subq={b['subquadratic']:.4f}, max={b['max_case_s']:.2f}s) | {b['id']}")

    print(
        f"\nRegime-switched meta-candidate R_regime_best: E_60={regime_best['E_60']:.4f} "
        f"(tight={best_tight['id']} [{best_tight['tight']:.4f}], subq={best_subq['id']} [{best_subq['subquadratic']:.4f}], "
        f"gain over uniform={regime_best['beats_uniform_by']:.4f}; threshold=0.05)"
    )

    out_path = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out_obj = {
        'meta': {
            'task': 'memory-convex-opt-v2',
            'selection_doc': 'tasks/memory-convex-opt/references/r2/SELECTION.md',
            'n_instances': len(specs),
            'n_configs_total': len(grid),
            'n_candidates': len(candidates),
            'n_valid': len(valid),
            'wall_s': round(time.perf_counter() - t0, 2),
        },
        'weak': weak,
        'r1_strong': r1,
        'regime_best': regime_best,
        'ranked': ranked,
    }
    out_path.write_text(json.dumps(out_obj, indent=1) + '\n')
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
