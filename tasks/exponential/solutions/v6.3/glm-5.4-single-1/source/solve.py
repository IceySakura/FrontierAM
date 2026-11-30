#!/usr/bin/env python3
"""FAMEXP2: y = exp(-tL) b0 + t*phi1(-tL) b1 for symmetric PSD sparse L.

Method: one Chebyshev expansion of exp on [-t*Lambda, 0] is evaluated on the
augmented matrix [[-tL, t*b1], [0, 0]] with a Clenshaw recurrence.  That yields
both terms from a single sparse matvec per degree step.  Coefficients are the
exponentially scaled Bessel functions 2*ive(k, t*Lambda/2).
"""

import json
import struct
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ive


def _read_exact(stream, count):
    buf = bytearray()
    while len(buf) < count:
        chunk = stream.read(count - len(buf))
        if not chunk:
            raise EOFError("short read")
        buf.extend(chunk)
    return bytes(buf)


def _coefficients(a, eps):
    """Chebyshev coefficients of exp(z) for z in [-a, 0], mapped to [-1, 1].

    Returns (c, m) with c[k] = 2*ive(k, a/2) for k >= 1 and c[0] = ive(0, a/2),
    truncated at the smallest m whose value *and* first-derivative tails are
    below eps.  The derivative tail matters because the phi1 term is obtained
    as (p(z) - p(0)) / z, whose endpoint error is the derivative of the
    truncation error.
    """
    half = 0.5 * a
    limit = 1 << 22
    K = 128
    while True:
        k = np.arange(K + 1, dtype=np.float64)
        c = 2.0 * ive(k, half)
        c[0] *= 0.5
        tail = np.abs(c)[::-1]
        s_val = np.cumsum(tail)[::-1]
        s_der = np.cumsum(tail * (k[::-1] ** 2))[::-1] * (2.0 / a)
        # index j in the suffix arrays corresponds to coefficient j
        bad_val = s_val > eps
        bad_der = s_der > eps
        bad = bad_val | bad_der
        # smallest m such that all coefficients above m are acceptable
        # bad is non-increasing; find the first index where it turns False
        good = np.flatnonzero(~bad)
        if good.size:
            m = max(1, int(good[0]))
            return c[: m + 1].copy(), m
        if K >= limit:
            return c.copy(), K
        K *= 4


def _prepare(L, t, rtol, atol, n):
    state = {"n": n, "t": t, "L": L, "rtol": rtol, "atol": atol}
    if L.nnz == 0 or t == 0.0:
        state["mode"] = "zero"
        return state
    # Lambda = ||L||_inf >= lambda_max(L) for symmetric PSD L.
    counts = np.diff(L.indptr)
    rowsum = np.bincount(
        np.repeat(np.arange(n, dtype=np.int64), counts),
        weights=np.abs(L.data), minlength=n)
    lam = float(rowsum.max()) if rowsum.size else 0.0
    if not (lam > 0.0) or not np.isfinite(lam):
        state["mode"] = "zero"
        return state
    a = t * lam
    if not np.isfinite(a) or a <= 0.0:
        state["mode"] = "zero"
        return state
    eps = max(1e-300, min(rtol, atol) * 1e-2)
    c, m = _coefficients(a, eps)
    state.update(mode="cheb", a=a, lam=lam, c=c, m=m,
                 gamma=2.0 / lam, scaled_lam=lam * t)
    return state


def _solve(state, b0, b1):
    mode = state["mode"]
    if mode == "zero":
        y = b0.copy()
        if state["t"] != 0.0:
            y += state["t"] * b1
        return y
    L = state["L"]
    n = state["n"]
    c = state["c"]
    m = state["m"]
    gamma = state["gamma"]          # 2 / Lambda
    # V2 holds [b0, gamma*b1]; the scalar pair is [c_k, 2*gamma*s].
    V2 = np.empty((n, 2), dtype=np.float64)
    V2[:, 0] = b0
    V2[:, 1] = b1
    coeff = np.empty(2, dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)   # b_{k+1}
    v = np.zeros(n, dtype=np.float64)   # b_{k+2}
    s = 0.0
    s2 = 0.0
    for k in range(m, 0, -1):
        x = L @ u                     # L u
        x *= -gamma                   # -gamma*L u
        x += u                        # u - gamma*L u
        x *= 2.0
        x -= v
        coeff[0] = c[k]
        coeff[1] = 2.0 * gamma * s
        x += V2 @ coeff
        v = u
        u = x
        s, s2 = c[k] + 2.0 * s - s2, s
    x = L @ u
    x *= -gamma
    x += u
    coeff[0] = c[0]
    coeff[1] = gamma * s
    x += V2 @ coeff
    x -= v
    return x


def main():
    out = sys.stdout.buffer
    inp = sys.stdin.buffer
    out.write(b"READY\n")
    out.flush()
    if _read_exact(inp, 8) != b"FAMEXP2\n":
        return 1
    (length,) = struct.unpack("<I", _read_exact(inp, 4))
    meta = json.loads(_read_exact(inp, length).decode("utf-8"))
    n = int(meta["n"])
    nnz = int(meta["nnz"])
    requests = int(meta["requests"])
    t = float(meta["t"])
    rtol = float(meta["rtol"])
    atol = float(meta["atol"])
    indptr = np.frombuffer(_read_exact(inp, 8 * (n + 1)), dtype="<u8").astype(np.int64)
    indices = np.frombuffer(_read_exact(inp, 4 * nnz), dtype="<u4").astype(np.int32)
    data = np.frombuffer(_read_exact(inp, 8 * nnz), dtype="<f8").astype(np.float64)
    L = csr_matrix((data, indices, indptr), shape=(n, n), copy=False)
    state = _prepare(L, t, rtol, atol, n)
    for _ in range(requests):
        b0 = np.frombuffer(_read_exact(inp, 8 * n), dtype="<f8").astype(np.float64)
        b1 = np.frombuffer(_read_exact(inp, 8 * n), dtype="<f8").astype(np.float64)
        y = np.ascontiguousarray(_solve(state, b0, b1), dtype="<f8")
        out.write(y.tobytes())
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
