"""`memory-convex-opt` v3 strong human reference (`r3/strong`): the reference paper's own algorithm.

Paper: C. Lemarechal, A. Nemirovskii & Y. Nesterov, *New variants of bundle methods*,
Mathematical Programming 69 (1995) 111-147 -- the bundle-level method (Algorithm 2.1): maintain a
piecewise-linear lower model m_k, set the level l_k = lam * f_low + (1 - lam) * f_best, and project
the current iterate onto {x : m_k(x) <= l_k} intersected with the unit ball.

Guarantee proved in that paper for this algorithm: O(C(lam) * M^2 * D_X^2 / eps^2) iterations for an
eps-solution on any closed convex f over a compact convex X; here M = 1 and D_X = 2, i.e. O(eps^-2)
queries. The rate is unimprovable for general nonsmooth convex optimisation (Nemirovski-Yudin 1983).

Configuration `F6a_lvl_f32_l0.0_g1.65`, selected strictly by the pre-registered public-only sweep over
the paper's own 22-configuration parameter grid (../SELECTION.md): lam = 0.0, gamma = 1.65, sequential
reference point x_ref = x_t, pairwise Kiwiel aggregation when the bundle is full, float32-packed cuts.
Only parameters and engineering (bundle bound, aggregation, packing) differ from the paper; the
algorithm's logic is unchanged.

The code below is extracted verbatim (AST dependency closure of f6_init / f6_step) from
../r2/sweep.py, the harness that produced the sweep numbers, so the frozen reference is line-for-line
the measured implementation. Pure NumPy + stdlib, no repo imports.
"""
from __future__ import annotations

import math
import struct

import numpy as np

CFG = {
    'id': 'F6a_lvl_f32_l0.0_g1.65',
    'family': 'F6_level',
    'ref_mode': 'x_t',
    'quant': 'float32',
    'lam': 0.0,
    'gamma': 1.65,
    'agg': 'pair_agg',
}


def f6_init(d: int, T: int, M_bytes: int, cfg: dict, hdr_pad: int = 0) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    hdr = struct.pack('<dII', float('inf'), 0, 0) + b'\x00' * hdr_pad
    return x0, hdr + x0.tobytes() + x0.tobytes()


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


def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    return f6_init(d, T, M_bytes, CFG)


def step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, state: bytes) -> tuple[np.ndarray, bytes]:
    return f6_step(d, T, M_bytes, t, f, g, state, CFG)
