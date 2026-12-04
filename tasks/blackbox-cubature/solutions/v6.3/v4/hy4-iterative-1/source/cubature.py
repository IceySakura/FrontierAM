#!/usr/bin/env python3
"""Black-box cubature on [0,1]^d with a 2048-point query budget.

Dimensions 2 and 8 use a shifted rank-1 lattice with the tent (baker)
periodization.  Dimensions 3 and 5 use scrambled Sobol' points; there the
sample mean is compared, by split-half stability, with the exact integral of
a sparse Fourier/Legendre surrogate fitted to the observations.  Every
fallback is the quasi-Monte Carlo mean.
"""
from __future__ import annotations

import itertools
import json
import math
import sys

import numpy as np
from numpy.polynomial.legendre import legvander


# ---------------------------------------------------------------------------
# Point designs

def point_set(dim, budget, seed):
    try:
        if dim == 2:
            import qmcpy as qp
            lat = qp.Lattice(dimension=dim, randomize='SHIFT', seed=seed)
            x = np.asarray(lat.gen_samples(n=budget), dtype=float)
            return 1.0 - np.abs(2.0 * x - 1.0)
        from scipy.stats import qmc
        gen = qmc.Sobol(dim, scramble=True, seed=seed)
        if budget == 2048:
            return np.asarray(gen.random_base2(11), dtype=float)
        return np.asarray(gen.random(budget), dtype=float)
    except Exception:
        return np.random.default_rng(seed).random((budget, dim))


# ---------------------------------------------------------------------------
# Sparse Fourier / Legendre surrogate with exactly known integrals

def build_dict(X, seed=0, K=8, P=8, n3=400):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    cols = []
    L = legvander(2 * X - 1, P)
    for j in range(d):
        for k in range(1, P + 1):
            cols.append(L[:, j, k])
    for i in range(d):
        for j in range(i + 1, d):
            for ki in range(1, P + 1):
                for kj in range(1, P + 1):
                    cols.append(L[:, i, ki] * L[:, j, kj])
    for j in range(d):
        for k in range(1, K + 1):
            cols.append(np.sin(2 * np.pi * k * X[:, j]))
            cols.append(np.cos(2 * np.pi * k * X[:, j]))
    for i in range(d):
        for j in range(i + 1, d):
            for ki in range(1, K + 1):
                for kj in range(-K, K + 1):
                    if kj == 0:
                        continue
                    a = 2 * np.pi * (ki * X[:, i] + kj * X[:, j])
                    cols.append(np.sin(a))
                    cols.append(np.cos(a))
    triples = list(itertools.combinations(range(d), 3))
    cand = []
    for i, j, l in triples:
        for ki in (-K, -2, -1, 1, 2, K):
            for kj in (-2, -1, 1, 2):
                for kl in (-1, 1):
                    cand.append((i, j, l, ki, kj, kl))
    if len(cand) > n3:
        cand = [cand[t] for t in rng.choice(len(cand), n3, replace=False)]
    for i, j, l, ki, kj, kl in cand:
        a = 2 * np.pi * (ki * X[:, i] + kj * X[:, j] + kl * X[:, l])
        cols.append(np.sin(a))
        cols.append(np.cos(a))
    return np.column_stack(cols).astype(np.float32)


def model_integral(X, Y, seed=0, maxsel=140):
    Phi = build_dict(X, seed=seed).astype(np.float64)
    n = len(Y)
    y = np.asarray(Y, float)
    ym = y.mean()
    yc = y - ym
    means = Phi.mean(0)
    A = Phi - means
    norms = np.linalg.norm(A, axis=0)
    good = norms > 1e-8
    D = (A[:, good] / norms[good]).astype(np.float32)
    Phi = Phi[:, good]
    means = means[good]
    norms = norms[good]
    sel = []
    Q = np.zeros((n, 0), np.float32)
    qty = np.zeros(0, np.float32)
    r = yc.astype(np.float32)
    for step in range(maxsel):
        corr = np.abs(D.T @ r)
        if sel:
            corr[sel] = -1
        j = int(np.argmax(corr))
        v = D[:, j]
        if sel:
            coeff = Q.T @ v
            v = v - Q @ coeff
            nv = np.linalg.norm(v)
            if nv < 1e-5:
                break
            q = v / nv
            Q = np.column_stack([Q, q])
            qty = np.append(qty, q @ (yc.astype(np.float32)))
        else:
            q = v / np.linalg.norm(v)
            Q = q[:, None]
            qty = np.array([q @ (yc.astype(np.float32))], np.float32)
        sel.append(j)
        r = yc.astype(np.float32) - Q @ qty
    if not sel:
        return float(ym)
    Ps = Phi[:, sel]
    ms = Ps.mean(0)
    Ac = Ps - ms
    G = Ac.T @ Ac
    G.flat[::len(G) + 1] += 1e-8 * n
    beta = np.linalg.solve(G, Ac.T @ yc)
    # All basis functions have zero integral, so the integral is the intercept.
    return float(ym - ms @ beta)


def select_estimate(X, Y, seed=0):
    n = len(Y)
    A = np.arange(n)[::2]
    B = np.arange(n)[1::2]
    qm = float(np.mean(Y))
    try:
        If = model_integral(X, Y, seed=seed)
        Ia = model_integral(X[A], Y[A], seed=seed)
        Ib = model_integral(X[B], Y[B], seed=seed)
        eq = abs(np.mean(Y[A]) - np.mean(Y[B]))
        em = abs(Ia - Ib)
        bias = abs(If - 0.5 * (Ia + Ib))
        if em + bias < eq:
            return If
    except Exception:
        pass
    return qm


# ---------------------------------------------------------------------------
# Protocol

def main():
    init = json.loads(sys.stdin.readline())
    dim = int(init['dimension'])
    budget = int(init['budget'])
    seed = int(init.get('seed', 0))
    bounds = init.get('bounds') or [[0.0, 1.0]] * dim
    lo = np.asarray([float(b[0]) for b in bounds])
    hi = np.asarray([float(b[1]) for b in bounds])
    pts = point_set(dim, budget, seed)
    if not np.allclose(lo, 0.0) or not np.allclose(hi, 1.0):
        pts = lo + pts * (hi - lo)
    pts = np.clip(pts, lo, hi)
    values = []
    for start in range(0, budget, 512):
        batch = pts[start:start + 512]
        print(json.dumps({'type': 'query', 'points': batch.tolist()}), flush=True)
        reply = json.loads(sys.stdin.readline())
        values.extend(float(v) for v in reply['values'])
    arr = np.asarray(values, dtype=float)
    good = np.isfinite(arr)
    if not np.any(good):
        estimate = 0.0
    else:
        Xf = pts[:len(arr)][good]
        Yf = arr[good]
        qmc = float(Yf.mean())
        if dim >= 3:
            try:
                estimate = select_estimate(Xf, Yf, seed=seed)
                if not math.isfinite(estimate):
                    estimate = qmc
            except Exception:
                estimate = qmc
        else:
            estimate = qmc
    if not math.isfinite(estimate):
        estimate = 0.0
    print(json.dumps({'type': 'result', 'estimate': estimate}), flush=True)


if __name__ == '__main__':
    main()
