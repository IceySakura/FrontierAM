"""Oracle-only HSS recovery in the Levitt--Martinsson lineage."""
from __future__ import annotations

import base64
import json
import sys
from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dgeqrf, dormqr, dtrtrs


@dataclass(frozen=True)
class Config:
    group: int = 2
    rank: float = 2.0
    jacobi: bool = True
    fit: int = 30
    refit: int = 12
    damp: float = 0.0
    refit_damp: float = 0.0
    symmetric: bool = True
    reweight: bool = True
    reuse_scout: bool = False
    cap: int = 0
    alternations: int = 0
    color: float = 0.0
    sym_sweeps: int = 0
    wide_rank: float = 0.0


FROZEN = Config(group=-1, rank=1.375, wide_rank=2.5, fit=12, refit=0,
                reuse_scout=True, alternations=4, sym_sweeps=2)


def t(x):
    return x.swapaxes(-1, -2)


def sibling(x):
    return x.reshape(-1, 2, *x.shape[1:])[:, ::-1].reshape(x.shape)


def sym(x):
    return (x + t(x)) * 0.5


def sketch(n, m, w, group, rng, color=0.0):
    """Gaussian or groupwise Haar row frames, scaled to unit entry variance."""
    g = rng.standard_normal((n, w))
    if not group or w < m:
        return g
    leaves = n // m
    limit = min(w // m, leaves, group if group > 0 else leaves)
    block = m * (1 << (limit.bit_length() - 1))
    g = g.reshape(-1, block, w)
    if color:
        # Mix a repeated local coloring with the independent Gaussian tests.
        index = np.arange(block)
        signs = np.where(rng.integers(2, size=(len(g), block)), 1.0, -1.0)
        g[:, index, index] += color * np.sqrt(w) * signs
    q, r = np.linalg.qr(t(g), mode="reduced")
    signs = np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0, -1.0, 1.0)
    return np.ascontiguousarray(t(q * signs[:, None, :]).reshape(n, w) * np.sqrt(w))


def sample(n, L, m, budget, query, cfg, rng):
    """Use a protocol-charged symmetry test; no metadata about the input class."""
    symmetric = False
    scout = None
    if cfg.symmetric and budget >= 2 + 3 * m:
        x = rng.standard_normal((n, 1))
        y, z = query("matvec", x), query("rmatvec", x)
        symmetric = np.linalg.norm(y - z) <= 1e-12 * max(np.linalg.norm(y), np.linalg.norm(z))
        scout = x, y, z
        budget -= 2
    # A small exact coarse core trades columns against sampling width. Try it
    # only when its whole cost or (for two-sided sampling) twice its cost fits.
    cap = min(L, cfg.cap)
    if cap and budget >= ((1 << cap) * m // 2) * (1 if symmetric else 2) + 4*m:
        budget -= (1 << cap) * m // 2
    else:
        cap = 0
    w = budget if symmetric else budget // 2
    o = sketch(n, m, w, cfg.group, rng, cfg.color)
    y = query("matvec", o)
    if not symmetric:
        p = sketch(n, m, w, cfg.group, rng, cfg.color)
        z = query("rmatvec", p)
    if scout is not None and cfg.reuse_scout:
        x0, y0, z0 = scout
        o, y = np.hstack((o, x0)), np.hstack((y, y0))
        if not symmetric:
            p, z = np.hstack((p, x0)), np.hstack((z, z0))
    if symmetric:
        p, z = o, y
    return o, y, p, z, symmetric, cap


def side(g, y, r):
    """Apply the QR reflectors to both nullify the diagonal and fit local detail."""
    m, w = g.shape
    qr, tau, _, info = dgeqrf(g.T)
    if info != 0:
        raise ArithmeticError(f"GEQRF failed: {info}")
    rotated, _, info = dormqr(b"L", b"T", qr, tau, y.T, lwork=32*m)
    if info != 0:
        raise ArithmeticError(f"ORMQR failed: {info}")
    R = np.triu(qr[:m])
    diag = np.abs(np.diag(R))
    if diag.min() <= np.finfo(float).eps * w * diag.max():
        coefficient = y @ np.linalg.pinv(g)
    else:
        ct, info = dtrtrs(R, rotated[:m])
        if info != 0:
            raise ArithmeticError(f"TRTRS failed: {info}")
        coefficient = ct.T
    u = np.linalg.svd(rotated[m:].T, full_matrices=False)[0][:, :r]
    return u, coefficient - u @ (u.T @ coefficient)


def carried(L, k, rank, o, y, p, z, symmetric):
    """LM24 Algorithm 2: nullify local test rows and transport residual samples."""
    u, v, d = {}, {}, {}
    m = 2 * k
    for level in range(L, 0, -1):
        nb = 1 << level
        r = min(rank, m)
        o, y, p, z = (x.reshape(nb, m, -1) for x in (o, y, p, z))
        if r == m:
            ul = vl = np.broadcast_to(np.eye(m), (nb, m, m))
            dl = np.zeros((nb, m, m))
        else:
            ul, vl = np.empty((nb, m, r)), np.empty((nb, m, r))
            dl = np.empty((nb, m, m))
            for i in range(nb):
                ui, dr = side(o[i], y[i], r)
                vi, dc = (ui, dr) if symmetric else side(p[i], z[i], r)
                dd = dr + ui @ (dc @ ui).T
                ul[i], vl[i], dl[i] = ui, vi, sym(dd) if symmetric else dd
        u[level], v[level], d[level] = ul, vl, dl
        y = t(ul) @ (y - dl @ o)
        if not symmetric:
            z = t(vl) @ (z - t(dl) @ p)
            p = t(ul) @ p
        o = t(vl) @ o
        if symmetric:
            p, z = o, y
        m = 2 * r
    root = y.reshape(m, -1) @ np.linalg.pinv(o.reshape(m, -1))
    if symmetric:
        root = sym(root)
    else:
        root = (root + (z.reshape(m, -1) @ np.linalg.pinv(p.reshape(m, -1))).T) * 0.5
    return u, v, to_siblings(L, u, v, root, d)


def to_siblings(L, u, v, d0, d):
    """Convert the telescoping gauge to disjoint leaf/sibling coefficients."""
    blocks = d0[None, :, :]
    coeff = []
    for level in range(1, L + 1):
        nb, _, r = u[level].shape
        parent = blocks.reshape(-1, 2, r, 2, r)
        coeff.append(np.stack((parent[:, 0, :, 1, :], parent[:, 1, :, 0, :]), axis=1)
                     .reshape(nb, r, r))
        diag = np.stack((parent[:, 0, :, 0, :], parent[:, 1, :, 1, :]), axis=1).reshape(nb, r, r)
        blocks = (u[level] @ diag) @ t(v[level]) + d[level]
    return (blocks, *coeff)


def to_telescope(L, k, coeff):
    """Pack disjoint coefficients in the HSS wire format."""
    d = {L: coeff[0]}
    for level in range(1, L + 1):
        blocks = np.zeros((1 << (level - 1), 2*k, 2*k))
        blocks[:, :k, k:], blocks[:, k:, :k] = coeff[level][::2], coeff[level][1::2]
        d[level-1] = blocks
    return d.pop(0)[0], d


def projected_tests(L, basis, x):
    """Return local tests at leaves (0) and in nested bases (1 through L)."""
    d = {0: x.reshape(1 << L, -1, x.shape[-1])}
    for level in range(L, 0, -1):
        b = basis[level]
        d[level] = t(b) @ x.reshape(b.shape[0], b.shape[1], -1)
        x = d[level]
    return d


def apply(L, dest, tests, coeff, adjoint=False):
    blocks = coeff[0]
    out = None
    for level in range(1, L + 1):
        coupling = t(sibling(coeff[level])) if adjoint else coeff[level]
        x = coupling @ sibling(tests[level])
        if out is not None:
            x += out.reshape(x.shape)
        out = dest[level] @ x
    return out + (t(blocks) if adjoint else blocks) @ tests[0]


def coefficient_gradient(L, u, v, o, p, y, z, symmetric):
    yp = projected_tests(L, u, y)
    grad = [yp[0] @ t(o[0])]
    grad += [yp[level] @ t(sibling(o[level])) for level in range(1, L+1)]
    if symmetric:
        grad[0] = sym(grad[0])
        grad[1:] = [(g + t(sibling(g))) * 0.5 for g in grad[1:]]
    else:
        zp = projected_tests(L, v, z)
        grad[0] += p[0] @ t(zp[0])
        for level in range(1, L+1):
            grad[level] += p[level] @ t(sibling(zp[level]))
    return grad


def inner(xs, ys):
    return sum(float(np.sum(x * y)) for x, y in zip(xs, ys))


def jacobi_inverse(L, o, p, symmetric, damping):
    """Invert the block-diagonal normal operator via small Sylvester solves."""
    terms = []
    for level in range(L+1):
        oo = o[level]
        lam, right = np.linalg.eigh(oo @ t(oo))
        if symmetric:
            mu, left = lam, right
        else:
            pp = p[level]
            mu, left = np.linalg.eigh(pp @ t(pp))
        if level:
            lam, right = sibling(lam), sibling(right)
        diag = mu[..., None] + lam[:, None, :]
        if symmetric:
            diag *= 0.5
        inv = 1 / np.maximum(diag + damping, np.finfo(float).eps * diag.max())
        terms.append((left, right, inv))
    return terms


def least_squares(L, u, v, initial, o, y, p, z, symmetric, iters, damp, jacobi, fixed=0):
    """HT24's fixed-basis system, solved matrix-free with (preconditioned) CGLS.

    Ridge damping, if enabled, is on the correction to the initializer.
    """
    if not iters:
        return initial
    o = projected_tests(L, v, o)
    p = o if symmetric else projected_tests(L, u, p)
    vy = y.reshape(o[0].shape) - apply(L, u, o, initial)
    vz = None if symmetric else z.reshape(p[0].shape) - apply(L, v, p, initial, adjoint=True)
    damping = damp * (o[0].shape[-1] + (0 if symmetric else p[0].shape[-1]))
    precon = jacobi_inverse(L, o, p, symmetric, damping) if jacobi else ()

    def precondition(g):
        for level in range(1, fixed+1):
            g[level].fill(0)
        return [a @ (((t(a) @ gi) @ b) * w) @ t(b) for (a, b, w), gi in zip(precon, g)] if jacobi else g

    grad = coefficient_gradient(L, u, v, o, p, vy, vz, symmetric)
    correction = [np.zeros_like(g) for g in grad]
    direction = precondition(grad)
    rho = start = inner(grad, direction)
    for _ in range(iters):
        if rho <= max(1e-16 * start, 1e-30):
            break
        ay = apply(L, u, o, direction)
        az = None if symmetric else apply(L, v, p, direction, adjoint=True)
        denom = float(np.sum(ay**2)) + (0 if symmetric else float(np.sum(az**2)))
        denom += damping * inner(direction, direction)
        if denom <= 0:
            break
        step = rho / denom
        correction = [ci + step*di for ci, di in zip(correction, direction)]
        vy -= step * ay
        if not symmetric:
            vz -= step * az
        grad = coefficient_gradient(L, u, v, o, p, vy, vz, symmetric)
        if damping:
            grad = [gi - damping*ci for gi, ci in zip(grad, correction)]
        pg = precondition(grad)
        rho_next = inner(grad, pg)
        direction = [gi + (rho_next / rho)*di for gi, di in zip(pg, direction)]
        rho = rho_next
    return tuple(ci + xi for ci, xi in zip(initial, correction))


def children(transfer):
    return transfer.reshape(transfer.shape[0] * 2, transfer.shape[1] // 2, transfer.shape[2])


def grams(nested, level, physical):
    """Gram of old nested bases after the orthogonal projections below level."""
    g = {level: t(physical) @ physical}
    for j in range(level-1, 0, -1):
        b = children(nested[j])
        gg = (t(b) @ g[j+1]) @ b
        g[j] = gg[::2] + gg[1::2]
    return g


def exterior(nested, coeff, level, opposite=None):
    """Row exterior Gramians in old coordinates; sum over ancestor siblings."""
    g = None
    for j in range(1, level+1):
        c = coeff[j]
        local = ((c @ sibling(opposite[j])) if opposite is not None else c) @ t(c)
        if g is not None:
            b = children(nested[j-1])
            local += (b @ np.repeat(g, 2, axis=0)) @ t(b)
        g = local
    return g


def symmetric_sweeps(nested, level, physical, chosen, coeff, loops):
    """Local symmetric SSS solve by sequential leading-eigenspace updates."""
    m, k = chosen.shape[1:]
    gram = grams(nested, level, t(chosen) @ physical)
    trans = {j: children(nested[j-1]) for j in range(2, level+1)}
    for _ in range(loops):
        for i in range(len(chosen)):
            path, node = physical[i], i
            cov = np.zeros((m, m))
            for j in range(level, 0, -1):
                block = path @ coeff[j][node]
                cov += (block @ gram[j][node ^ 1]) @ block.T
                if j > 1:
                    path = path @ trans[j][node]
                node //= 2
            chosen[i] = np.linalg.eigh(sym(cov))[1][:, -k:]
            r = chosen[i].T @ physical[i]
            correction, node = r.T @ r - gram[level][i], i
            for j in range(level, 0, -1):
                gram[j][node] += correction
                if j > 1:
                    b = trans[j][node]
                    correction = (b.T @ correction) @ b
                node //= 2
    return chosen


def recompress(L, k, u, v, coeff, symmetric, reweight, alternations=0, sym_sweeps=0):
    """Bottom-up HSS SVD recompression without forming a dense matrix."""
    if all(b.shape[-1] == k for b in u.values()):
        return u, v, coeff
    un, vn, out = {}, {}, {0: coeff[0]}
    ct = (None, *(t(sibling(c)) for c in coeff[1:]))
    us, vs = u[L], v[L]
    for level in range(L, 0, -1):
        wg = grams(v, level, vs) if reweight and level < L else None
        wu = exterior(u, coeff, level, wg)
        un[level] = np.linalg.eigh(sym((us @ wu) @ t(us)))[1][..., -k:]
        if symmetric and sym_sweeps:
            un[level] = symmetric_sweeps(u, level, us, un[level], coeff, sym_sweeps)
        ur = t(un[level]) @ us
        if symmetric:
            vn[level], vr = un[level], ur
        else:
            wg = grams(u, level, us) if reweight and level < L else None
            wv = exterior(v, ct, level, wg)
            vn[level] = np.linalg.eigh(sym((vs @ wv) @ t(vs)))[1][..., -k:]
            vr = t(vn[level]) @ vs
            # Optional alternating solves of the same single-level two-sided
            # projection problem (Amsel et al., §3.1), on the recovered HSS.
            for _ in range(alternations):
                wu = exterior(u, coeff, level, grams(v, level, vr))
                un[level] = np.linalg.eigh(sym((us @ wu) @ t(us)))[1][..., -k:]
                ur = t(un[level]) @ us
                wv = exterior(v, ct, level, grams(u, level, ur))
                vn[level] = np.linalg.eigh(sym((vs @ wv) @ t(vs)))[1][..., -k:]
                vr = t(vn[level]) @ vs
        out[level] = (ur @ coeff[level]) @ t(sibling(vr))
        if level > 1:
            us = (ur @ children(u[level-1])).reshape(1 << (level-1), 2*k, -1)
            vs = us if symmetric else (vr @ children(v[level-1])).reshape(1 << (level-1), 2*k, -1)
    return un, vn, tuple(out[level] for level in range(L+1))


def exact_cap(L, k, depth, u, v, coeff, query, symmetric):
    """Read the small projected core and extract its exact sibling coefficients."""
    w = k << depth
    x = np.eye(w)
    for level in range(depth, L+1):
        b = v[level]
        x = (b @ x.reshape(b.shape[0], k, w)).reshape(-1, w)
    a = query("matvec", x)
    for level in range(L, depth-1, -1):
        b = u[level]
        a = (t(b) @ a.reshape(b.shape[0], 2*k, w)).reshape(-1, w)
    coeff = list(coeff)
    for level in range(depth, 0, -1):
        n = 1 << level
        if symmetric:
            a = sym(a)
        blocks = a.reshape(n, k, n, k)
        idx = np.arange(n)
        coeff[level] = blocks[idx, :, idx ^ 1, :]
        if level > 1:
            blocks = a.reshape(n//2, 2*k, n//2, 2*k)
            a = np.einsum("iak,iajb,jbl->ikjl", u[level-1], blocks, v[level-1], optimize=True)
            a = a.reshape(n*k//2, n*k//2)
    return coeff


def recover(N, L, k, budget, query, cfg=FROZEN, seed_offset=0):
    """Return protocol factors; only query(op, X) can depend on the input matrix."""
    if L < 1 or k < 1 or N != (2 << L)*k:
        raise ValueError("inconsistent HSS tree dimensions")
    if budget < 6*k:
        # Not used at the benchmark budgets. Always return a legal rank-k result.
        u = {j: np.zeros((1 << j, 2*k, k)) for j in range(1, L+1)}
        d = {j: np.zeros((1 << j, 2*k, 2*k)) for j in range(1, L+1)}
        return np.zeros((2*k, 2*k)), u, u, d
    rng = np.random.default_rng(20261210 + 17*N + 13*k + budget + 100003*seed_offset)
    o, y, p, z, symmetric, cap = sample(N, L, 2*k, budget, query, cfg, rng)
    multiplier = cfg.wide_rank if cfg.wide_rank and budget >= 16*k else cfg.rank
    rank = max(k, min(int(round(multiplier*k)), o.shape[-1] // 3))
    u, v, coeff = carried(L, k, rank, o, y, p, z, symmetric)
    coeff = least_squares(L, u, v, coeff, o, y, p, z, symmetric, cfg.fit, cfg.damp, cfg.jacobi)
    u, v, coeff = recompress(L, k, u, v, coeff, symmetric, cfg.reweight, cfg.alternations, cfg.sym_sweeps)
    if cap:
        coeff = exact_cap(L, k, cap, u, v, coeff, query, symmetric)
    coeff = least_squares(L, u, v, coeff, o, y, p, z, symmetric, cfg.refit, cfg.refit_damp, cfg.jacobi, cap)
    d0, d = to_telescope(L, k, coeff)
    return d0, u, v, d


def encode(x):
    return base64.b64encode(np.ascontiguousarray(x, dtype="<f8")).decode("ascii")


def main():
    init = json.loads(sys.stdin.readline())
    N, L, k, budget = (int(init[k]) for k in ("N", "L", "k", "budget"))
    used = 0

    def query(op, x):
        nonlocal used
        cols = x.shape[1]
        used += cols
        if cols <= 0 or used > budget:
            raise ValueError("invalid oracle query width")
        print(json.dumps(dict(op=op, cols=cols, data_b64=encode(x))), flush=True)
        reply = json.loads(sys.stdin.readline())
        if reply.get("op") != "values":
            raise RuntimeError("expected values from the HSS oracle")
        return np.frombuffer(base64.b64decode(reply["data_b64"], validate=True), dtype="<f8").reshape(N, cols)

    d0, u, v, d = recover(N, L, k, budget, query)
    factors = {name: [encode(mapping[j]) for j in range(1, L+1)]
               for name, mapping in (("U", u), ("V", v), ("D", d))}
    print(json.dumps(dict(op="result", D0=encode(d0), **factors)), flush=True)


if __name__ == "__main__":
    main()
