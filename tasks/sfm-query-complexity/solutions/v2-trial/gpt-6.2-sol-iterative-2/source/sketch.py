"""Mincut proposals from a positive completion of a few measured matrix products."""

import numpy as np


def cut_fit(d, P, Q, kernel, iterations=20):
    """Fit W>=0, W=W^T, diag(W)=0 to W P ~ Q by alternating projections."""
    n = len(d)
    gram = P.T @ P
    pi = np.linalg.pinv(gram, rcond=1e-10) @ P.T
    # Orthogonal projection onto symmetric constraints, when consistent.
    # Inconsistent nonlinear sketches need not be exactly matched.
    const = Q @ pi
    diagonal = P @ (pi @ const.T)
    const = const + const.T - .5 * (diagonal + diagonal.T)
    # const is symmetric. Use a soft update on nonlinear sketches as well.
    W = kernel.copy()
    for _ in range(iterations):
        delta = (W @ P) @ pi
        W += const - delta - delta.T + P @ (pi @ delta)
        np.maximum(W, 0, out=W)
        W.flat[::n + 1] = 0
    return W


def kernel_prior(d, F, strength, bandwidth):
    pairwise = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=2)
    D = max(1e-14, float(np.quantile(pairwise, bandwidth)))
    A = 1.0 + strength * np.exp(-pairwise / D)
    np.fill_diagonal(A, 0)
    v = d / np.sqrt(d.sum())
    for _ in range(20):
        v *= np.sqrt(d / np.maximum(1e-15, v * (A @ v)))
    return A * v[:, None] * v[None, :]


def cut(W, a):
    """Binary mincut proposal from a floating surrogate (integerized capacities)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    n = len(a)
    c = np.zeros((n + 2, n + 2))
    c[:n, :n] = W
    c[n, :n] = np.maximum(-a, 0)
    c[:n, n + 1] = np.maximum(a, 0)
    scl = (2 ** 30) / max(1e-60, float(c.sum()))
    net = csr_matrix(np.round(c * scl).astype(np.int32))
    flow = maximum_flow(net, n, n + 1).flow
    residual = (net - flow).tocsr()
    residual.eliminate_zeros()
    seen = breadth_first_order(residual, n, directed=True, return_predecessors=False)
    chosen = np.zeros(n + 2, dtype=bool)
    chosen[seen] = True
    return chosen[:n]


def infer_occupancy(g, mod, deg, rank):
    v = np.clip((g - mod) / deg, -1.0, 1.0)
    L, U = np.zeros(len(v)), np.ones(len(v))
    for _ in range(24):
        mid = (L + U) * .5
        mv = (1 - mid) ** (rank - 1) - mid ** (rank - 1)
        too_low = v < mv
        L, U = np.where(too_low, mid, L), np.where(too_low, U, mid)
    return (L + U) * .5


def proposals(o, mod, width, records, is_quadratic, allowance=60):
    n = o.n
    d = width / 2
    useful = [(s, g) for s, g in records if s not in (0, o.full) and np.isfinite(g).all()]
    if not useful or allowance < 5:
        return
    masks = [o.as_bool(s).astype(float) for s, _ in useful]
    # Center the design; the first column enforces total degree.
    P = np.column_stack([np.ones(n)] + [m - m.mean() for m in masks])
    ranks = [2] if is_quadratic else [5, 8]
    keys = []
    for rank in ranks:
        X = [(mod + d - g) / (2 * d) if is_quadratic else infer_occupancy(g, mod, d, rank)
             for _, g in useful]
        F = np.column_stack(X + [.08*np.log(d / np.median(d))])
        Q = np.column_stack([d] + [(x - m.mean())*d for x, m in zip(X, masks)])
        for strength, bandwidth in [(2, .2), (15, .12), (50, .06), (0, .2)]:
            W0 = kernel_prior(d, F, strength, bandwidth)
            W = cut_fit(d, P, Q, W0, 24 if is_quadratic else 10)
            if is_quadratic:
                fields = [mod, .86 * mod, 1.2 * mod, .72 * mod]
            else:
                # Use observed cut values to put the quadratic approximation
                # on the scale of the higher-order objective.
                ratios = [(o.cache[s] - (m @ mod)) /
                          max(1e-20, float(m @ W @ (1 - m)))
                          for (s, _), m in zip(useful, masks)]
                mult = np.clip(np.median(ratios), .12, 3)
                fields = [mod/mult, 1.24*mod/mult, .80*mod/mult, 1.50*mod/mult]
            keys += [o.as_mask(cut(W, a)) for a in fields]
    o.eval(keys, limit=allowance)
