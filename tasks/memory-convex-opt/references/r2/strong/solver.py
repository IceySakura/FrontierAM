"""Strong human reference r2 (50-point anchor) for memory-convex-opt v2.

Selected from the pre-registered 101-candidate public sweep in ../SELECTION.md
(E_60 = 2.4975 vs r1 strong 4.5061 and weak projected subgradient 6.3041; 0 failures):
  Bounded-Memory Level Bundle Method with Known Optimal Value F* = 0
  (Lemarechal, Nemirovski & Nesterov, Math. Program. 69, 1995, Algorithm 2.1;
   Kiwiel, LNCIS 74, Springer 1985 & Math. Program. 46, 1990;
   de Oliveira & Sagastizabal, SIAM J. Optim. 24, 2014):
    - Maintains current iterate x_t (float64), best iterate x_best (float64), and a bounded
      cutting-plane bundle of up to m_max <= 48 affine minorants (g_j, c_j) strictly packed
      inside M_bytes via per-vector symmetric 16-bit quantization (int16 + float32 scale,
      2d + 12 bytes per cut; gives 21-23 cuts in tight and 36-48 cuts in subquadratic).
    - Exploits known exact F* = 0 with target level ell_t = 0.35 * f_best, solving the exact
      m-dimensional dual NNLS QP min_{mu >= 0} 0.5 mu^T (G G^T) mu - b^T mu via Lawson-Hanson
      active set to project x_t onto L_t = {z : G z + c <= ell_t} (projected onto B_2^d).
    - Repairs any quantization-induced cut overshoot at x_t, verifies Euclidean ball-distance
      feasibility, and compresses a full bundle by dropping the most-slack inactive cut or
      performing exact KKT-preserving pairwise Kiwiel aggregation of the two smallest-multiplier
      active cuts.
"""
from __future__ import annotations

import struct

import numpy as np

LAM = 0.35
GAMMA = 1.0
M_CAP = 48
HDR_FMT = '<dII'  # f_best (8B), m_cur (4B), pad (4B) = 16 bytes
HDR_SIZE = 16


def _project_ball(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    return (x / nrm) if nrm > 1.0 else x


def _pack_int16(V: np.ndarray) -> bytes:
    """Pack shape (k, d) float64 rows as k float32 scales + (k, d) int16 entries."""
    k, _ = V.shape
    if k == 0:
        return b''
    scales = np.max(np.abs(V), axis=1).astype('<f4')
    scales_safe = np.where(scales > 1e-30, scales, np.float32(1e-30)).astype('<f4')
    scaled = (V / scales_safe[:, None].astype(np.float64)) * 32767.0
    Q = np.clip(np.rint(scaled), -32767.0, 32767.0).astype('<i2')
    return scales_safe.tobytes() + np.ascontiguousarray(Q, dtype='<i2').tobytes()


def _unpack_int16(buf: bytes, off: int, k: int, d: int) -> tuple[np.ndarray, int]:
    if k == 0:
        return np.zeros((0, d), dtype=np.float64), off
    scales = np.frombuffer(buf, dtype='<f4', count=k, offset=off).astype(np.float64)
    off += 4 * k
    Q = np.frombuffer(buf, dtype='<i2', count=k * d, offset=off).reshape(k, d).astype(np.float64)
    off += 2 * k * d
    return Q * (scales[:, None] / 32767.0), off


def _quantize_int16_vec(v: np.ndarray) -> np.ndarray:
    sc = float(np.float32(np.max(np.abs(v))))
    if sc <= 1e-30:
        return np.zeros_like(v, dtype=np.float64)
    q = np.clip(np.rint((v / sc) * 32767.0), -32767.0, 32767.0)
    return q * (sc / 32767.0)


def _solve_nnls_qp(Q: np.ndarray, b: np.ndarray) -> np.ndarray:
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
        d_inv = 1.0 / np.maximum(np.diag(Qreg), 1e-30)
        for _ in range(40):
            for i in range(m):
                r_i = float(np.dot(Qreg[i], mu)) - b[i]
                mu[i] = max(0.0, mu[i] - r_i * d_inv[i])
    return mu


def _compress_bundle(
    G: np.ndarray,
    c: np.ndarray,
    mu: np.ndarray,
    m_max: int,
    p_ref: np.ndarray,
    x_t: np.ndarray,
    f_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop most-slack inactive cut or pairwise-aggregate two smallest-multiplier active cuts."""
    k = G.shape[0]
    if k <= m_max:
        G_out = G.copy()
        c_out = c.copy()
        if k > 0:
            gq = _quantize_int16_vec(G_out[-1])
            G_out[-1] = gq
            c_out[-1] = f_t - float(np.dot(gq, x_t))
        return G_out, c_out

    pool_end = k - 1 if k > 1 else k
    mu_max = float(np.max(mu)) if len(mu) > 0 else 0.0
    inact = [j for j in range(pool_end) if mu[j] <= 1e-12 * max(mu_max, 1e-30)]

    if inact:
        vals = G[inact] @ p_ref + c[inact]
        j_drop = inact[int(np.argmin(vals))]
        keep = [j for j in range(k) if j != j_drop]
        G_out = G[keep].copy()
        c_out = c[keep].copy()
    elif pool_end >= 2:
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
        g_mq = _quantize_int16_vec(g_m)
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

    if G_out.shape[0] > 0:
        gq = _quantize_int16_vec(G_out[-1])
        G_out[-1] = gq
        c_out[-1] = f_t - float(np.dot(gq, x_t))
    return G_out, c_out


def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    hdr = struct.pack(HDR_FMT, float('inf'), 0, 0)
    state = hdr + x0.tobytes() + x0.tobytes()
    return x0, state


def step(
    d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, state: bytes
) -> tuple[np.ndarray, bytes]:
    f_best, m_cur, _ = struct.unpack(HDR_FMT, state[:HDR_SIZE])
    off = HDR_SIZE
    x = np.frombuffer(state, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(state, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    c_old = np.frombuffer(state, dtype='<f8', count=m_cur, offset=off).copy(); off += 8 * m_cur
    G_old, off = _unpack_int16(state, off, m_cur, d)

    fixed = HDR_SIZE + 16 * d
    m_max = min(M_CAP, max(1, (M_bytes - fixed) // (2 * d + 12)))

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, state

    # Repair stored cuts against exact oracle value f at x
    if m_cur > 0:
        c_old = np.minimum(c_old, f - G_old @ x)
    c_new = float(f) - float(np.dot(g, x))
    G_aug = np.vstack([G_old, g[None, :]]) if m_cur > 0 else g[None, :]
    c_aug = np.concatenate([c_old, [c_new]]) if m_cur > 0 else np.array([c_new], dtype=np.float64)

    ell = LAM * f_best
    max_s = 1.0 + float(np.linalg.norm(x)) + 1e-4

    # Solve Euclidean projection of x onto L_t = {z : G z + c <= ell}, with feasibility fallback
    G_use, c_use = G_aug, c_aug
    mu_use = np.zeros(G_aug.shape[0], dtype=np.float64)
    s_step = np.zeros(d, dtype=np.float64)
    for _attempt in range(4):
        b = G_use @ x + c_use - ell
        Q = G_use @ G_use.T
        mu = _solve_nnls_qp(Q, b)
        s = -(G_use.T @ mu)
        sn = float(np.linalg.norm(s))
        if np.all(np.isfinite(s)) and sn <= max_s:
            mu_use = mu
            s_step = s
            break
        k_u = G_use.shape[0]
        if k_u <= 1:
            g2 = float(np.dot(g, g))
            s_step = -((1.0 - LAM) * f / g2) * g if g2 > 1e-24 and f > 0 else np.zeros(d)
            mu_use = np.array([max(0.0, (1.0 - LAM) * f / max(g2, 1e-24))])
            break
        keep_n = max(1, k_u // 2)
        G_use = G_use[-keep_n:]
        c_use = c_use[-keep_n:]

    if float(np.linalg.norm(s_step)) < 1e-15 and f_best > 1e-15:
        g2 = float(np.dot(g, g))
        if g2 > 1e-24:
            x_next = _project_ball(x - ((1.0 - LAM) * f / g2) * g)
            p_ref = x_next
        else:
            x_next = x
            p_ref = x
    else:
        p_ref = x + s_step
        x_next = _project_ball(x + GAMMA * s_step)

    G_save, c_save = _compress_bundle(G_use, c_use, mu_use, m_max, p_ref, x, f)
    hdr = struct.pack(HDR_FMT, f_best, G_save.shape[0], 0)
    new_state = (
        hdr
        + np.ascontiguousarray(x_next, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + np.ascontiguousarray(c_save, dtype='<f8').tobytes()
        + _pack_int16(G_save)
    )
    return x_next, new_state
