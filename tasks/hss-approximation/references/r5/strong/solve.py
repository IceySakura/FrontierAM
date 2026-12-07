"""Yesypenko weak-admissibility recovery (arXiv:2610.04574v1, B.2–B.4).

The public sweep imports this same oracle-only kernel. Only main() speaks JSONL.
"""
from __future__ import annotations

import base64
import json
import sys

import numpy as np
from scipy.linalg.lapack import dgeqrf, dormqr, dtrtrs


def schedule(L, k, budget, target, mode):
    p = int(target[:-1]) * k if target.endswith("k") else int(target)
    t = 3 * k + p
    if mode == "full":
        R, s = L, t
    elif mode == "carried":
        R, s = 1, min(t, budget // 2)
    elif mode == "reduced":
        h = (budget - 2 * k) // 2
        R = min(L, max(1, h // t))
        s = min(t, h // R)
    else:
        raise ValueError(f"unknown schedule {mode}")
    if s < 3 * k + 2:
        raise ValueError("not enough queries for one admissible B.2 bank")
    levels = [L - (j * L) // R for j in range(R)]
    return dict(p_target=p, p_effective=s-3*k, s=s, fresh=levels,
                exact_root=mode != "carried",
                forward=R*s + (2*k if mode != "carried" else 0), adjoint=R*s)


def _side(G, Y):
    """B.2 lines 2–3,13–15: get full basis and Y G† without a dense null projector.

    Gᵀ=Q[R;0]. QᵀYᵀ has (YQ_range)ᵀ above and (YK)ᵀ below. K is
    determined by G alone. Since G has full row rank, (YG†)ᵀ=R⁻¹(YQ_range)ᵀ.
    """
    m, s = G.shape
    qr, tau, _, info = dgeqrf(G.T)
    if info:
        raise ArithmeticError(f"GEQRF: {info}")
    rot, _, info = dormqr(b"L", b"T", qr, tau, Y.T, lwork=32*m)
    if info:
        raise ArithmeticError(f"ORMQR: {info}")
    R = np.triu(qr[:m])
    sigma = np.linalg.svd(R, compute_uv=False)
    if not sigma[-1] > np.finfo(float).eps * s * sigma[0]:
        raise np.linalg.LinAlgError("local test failed numerical row rank")
    fit_t, info = dtrtrs(R, rot[:m])
    if info:
        raise ArithmeticError(f"TRTRS: {info}")
    # Full left basis (but do not request an s-by-s right basis at large widths).
    basis = np.linalg.svd(rot[m:].T, full_matrices=(s-m < m))[0]
    return basis, fit_t.T


def one_level(k, omega, psi, y, z, carry):
    """Weak B.2: self-neighbors only; zeros on SS; forward estimate on RR."""
    m, s = 2*k, omega.shape[1]
    nb = len(omega) // m
    U, V = np.empty((nb, m, k)), np.empty((nb, m, k))
    D = np.empty((nb, m, m))
    next_bank = tuple(np.empty((nb, k, s)) for _ in range(4)) if carry else ()
    for i, (o, p, a, b) in enumerate(zip(*(x.reshape(nb, m, s) for x in (omega, psi, y, z)))):
        u, forward_fit = _side(o, a)
        v, adjoint_fit = _side(p, b)
        us, ur, vs, vr = u[:, :k], u[:, k:], v[:, :k], v[:, k:]
        # (Vᵀ G)† = G† V: same extraction as in the rotated coordinates (2.5–6).
        row = (ur.T @ forward_fit) @ v
        sr = ((vr.T @ adjoint_fit) @ us).T
        detail = np.zeros((m, m))
        detail[k:, :], detail[:k, k:] = row, sr
        U[i], V[i], D[i] = us, vs, (u @ detail) @ v.T
        if carry:
            no, np_, ny, nz = next_bank
            no[i], np_[i] = vs.T @ o, us.T @ p
            ny[i] = us.T @ a - sr @ (vr.T @ o)
            nz[i] = vs.T @ b - row[:, :k].T @ (ur.T @ p)
    return U, V, D, tuple(x.reshape(nb*k, s) for x in next_bank)


def recover(N, L, k, budget, query, target, mode="reduced", seed_offset=0):
    """No entry access: query(op, X) is the *only* interface to A."""
    if N != (2 << L)*k:
        raise ValueError("inconsistent HSS tree dimensions")
    plan = schedule(L, k, budget, target, mode)
    rng = np.random.default_rng(20261207 + N*17 + k*13 + budget + seed_offset*100003)
    U, V, D = {}, {}, {}

    def projected(ell, X, trans=False):
        # (4.1): lift through finer surviving factors, query, project. No D subtraction.
        ncol = X.shape[1]
        source, dest = (U, V) if trans else (V, U)
        for lv in range(ell+1, L+1):
            X = (source[lv] @ X.reshape(1 << lv, k, ncol)).reshape(-1, ncol)
        Y = query("rmatvec" if trans else "matvec", np.ascontiguousarray(X))
        for lv in range(L, ell, -1):
            Y = (dest[lv].swapaxes(1, 2) @ Y.reshape(1 << lv, 2*k, ncol)).reshape(-1, ncol)
        return Y

    bank = ()
    for ell in range(L, 0, -1):
        if ell in plan["fresh"]:
            shape = ((2 << ell)*k, plan["s"])
            o, p = rng.standard_normal(shape), rng.standard_normal(shape)
            bank = o, p, projected(ell, o), projected(ell, p, trans=True)
        carry = ell-1 not in plan["fresh"] and (ell > 1 or not plan["exact_root"])
        U[ell], V[ell], D[ell], bank = one_level(k, *bank, carry)
    if plan["exact_root"]:
        D0 = projected(0, np.eye(2*k))
    else:
        o, _, y, _ = bank
        if np.linalg.matrix_rank(o) != 2*k:
            raise np.linalg.LinAlgError("terminal test failed numerical row rank")
        D0 = y @ np.linalg.pinv(o, rcond=np.finfo(float).eps*max(o.shape))
    return D0, U, V, D


def encode(x):
    return base64.b64encode(np.ascontiguousarray(x, dtype="<f8")).decode("ascii")


def decode(data, shape):
    return np.frombuffer(base64.b64decode(data, validate=True), dtype="<f8").reshape(shape).copy()


def main():
    init = json.loads(sys.stdin.readline())
    N, L, k, budget = (int(init[key]) for key in ("N", "L", "k", "budget"))
    used = 0

    def query(op, X):
        nonlocal used
        cols = X.shape[1]
        used += cols
        if used > budget:
            raise ValueError("query budget exceeded")
        print(json.dumps(dict(op=op, cols=cols, data_b64=encode(X))), flush=True)
        reply = json.loads(sys.stdin.readline())
        if reply.get("op") != "values":
            raise RuntimeError(f"oracle did not return values: {reply.get('error')}")
        return decode(reply["data_b64"], (N, cols))

    d0, u, v, d = recover(N, L, k, budget, query, FROZEN_TARGET)
    result = {key: [encode(mapping[i]) for i in range(1, L+1)]
              for key, mapping in (("U", u), ("V", v), ("D", d))}
    print(json.dumps(dict(op="result", D0=encode(d0), **result)), flush=True)


# Best of the eight preregistered reduced schedules. Never fit p to an input.
FROZEN_TARGET = "160"

if __name__ == "__main__":
    main()
