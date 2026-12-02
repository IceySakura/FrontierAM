"""Strong human reference r1 (50-point anchor) for memory-convex-opt-v1.

Selected from the pre-registered 76-config public sweep in ../SELECTION.md (E_36 = 4.3725 vs weak 6.3336):
  Low-Rank Spectral-Truncated Symmetric-Metric Shor's r-algorithm
  (Shor, Springer 1985; Kappel & Kuntsevich, Comput. Optim. Appl. 2000; float32 spectral basis storage):
    - Maintains symmetric PSD metric H = I - U diag(s) U^T with orthonormal U in R^{d x r} (float32),
      0 <= s_i <= 1 - 1e-6, strictly packed inside M_bytes.
    - Exact rank-1 Shor contraction (alpha = 2.0, beta^2 = 0.25) followed by (r+1)x(r+1) exact
      eigendecomposition and spectral truncation back to rank r.
    - Geometric step adaptation (h0 = 0.35, up = 1.2, dn = 0.8).
"""
from __future__ import annotations

import math
import struct

import numpy as np

ALPHA = 2.0
BETA2 = 1.0 / (ALPHA * ALPHA)
H0 = 0.35
UP = 1.20
DN = 0.80
S_CAP = 1.0 - 1e-6
HDR_FMT = '<dddI'  # f_best, f_prev, h, r_cur (28 bytes; pad to 32)
HDR_SIZE = 32


def _project_ball(x: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(x))
    return x / nrm if nrm > 1.0 else x


def _max_rank(d: int, M_bytes: int) -> int:
    # Layout: HDR(32) + x(8d) + x_best(8d) + g_prev(4d) + s(8*r) + U(4*d*r)
    fixed = HDR_SIZE + 20 * d
    return max(1, (M_bytes - fixed) // (4 * d + 8))


def _pack(f_best: float, f_prev: float, h: float, x: np.ndarray, x_best: np.ndarray,
          g_prev: np.ndarray, s: np.ndarray, U: np.ndarray) -> bytes:
    r = int(len(s))
    hdr = struct.pack(HDR_FMT, f_best, f_prev, h, r) + b'\x00' * (HDR_SIZE - struct.calcsize(HDR_FMT))
    return (
        hdr
        + np.ascontiguousarray(x, dtype='<f8').tobytes()
        + np.ascontiguousarray(x_best, dtype='<f8').tobytes()
        + np.ascontiguousarray(g_prev, dtype='<f4').tobytes()
        + np.ascontiguousarray(s, dtype='<f8').tobytes()
        + np.ascontiguousarray(U, dtype='<f4').tobytes()
    )


def _unpack(d: int, state: bytes):
    f_best, f_prev, h, r = struct.unpack(HDR_FMT, state[:struct.calcsize(HDR_FMT)])
    off = HDR_SIZE
    x = np.frombuffer(state, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    x_best = np.frombuffer(state, dtype='<f8', count=d, offset=off).copy(); off += 8 * d
    g_prev = np.frombuffer(state, dtype='<f4', count=d, offset=off).astype(np.float64); off += 4 * d
    s = np.frombuffer(state, dtype='<f8', count=r, offset=off).copy(); off += 8 * r
    U = np.frombuffer(state, dtype='<f4', count=d * r, offset=off).reshape(d, r).astype(np.float64) if r > 0 else np.zeros((d, 0), dtype=np.float64)
    return f_best, f_prev, h, x, x_best, g_prev, s, U


def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    x0 = np.zeros(d, dtype=np.float64)
    state = _pack(float('inf'), float('inf'), H0, x0, x0, np.zeros(d, dtype=np.float32),
                  np.zeros(0, dtype=np.float64), np.zeros((d, 0), dtype=np.float32))
    return x0, state


def step(
    d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, state: bytes
) -> tuple[np.ndarray, bytes]:
    f_best, f_prev, h, x, x_best, g_prev, s, U = _unpack(d, state)
    r_max = _max_rank(d, M_bytes)

    if f < f_best:
        f_best = float(f)
        x_best = x.copy()
    if t >= T:
        return x_best, state

    def apply_H(v: np.ndarray) -> np.ndarray:
        if U.shape[1] == 0:
            return v.copy()
        return v - U @ (s * (U.T @ v))

    if t >= 2:
        r_vec = g - g_prev
        Hr = apply_H(r_vec)
        rHr = float(np.dot(r_vec, Hr))
        if rHr > 1e-22:
            w = math.sqrt(1.0 - BETA2) * (Hr / math.sqrt(rHr))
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
                    s = np.clip(evals[:r_max], 0.0, S_CAP)
                    U = U_aug @ evecs[:, :r_max]
                else:
                    s = np.clip(evals, 0.0, S_CAP)
                    U = U_aug @ evecs
                if U.shape[1] > 1:
                    U, _ = np.linalg.qr(U, mode='reduced')

        if f < f_prev:
            h = min(h * UP, 1.0)
        else:
            h = max(h * DN, 1e-7)

    Hg = apply_H(g)
    gHg = float(np.dot(g, Hg))
    if gHg > 1e-22:
        x_next = _project_ball(x - h * (Hg / math.sqrt(gHg)))
    else:
        x_next = x

    new_state = _pack(f_best, float(f), h, x_next, x_best, g, s, U)
    return x_next, new_state
