"""Independent check of the exact harmonic Galerkin V-cycle (THEORY.md §2-4) and of Theorem 2 (§5).

Theorem 1 mechanism: at each level remove an independent set F of the current (filled) graph with
P = [I; -D_F^{-1} A_FC], A' = P^T A P exactly, forward Gauss-Seidel with C ordered before F (backward sweep after),
gamma = 1. The schedule here is my own greedy (min-degree maximal independent sets), not the candidate's
tree-decomposition contraction; the claim tested is that ANY such harmonic schedule gives Z = A^{-1}, and that on
bounded-treewidth graphs (trees, 2-trees, width-3 strips) the charged work stays linear.
Checks: Galerkin = Schur complement, SWCDDM preserved, explicit recursive Z equals A^{-1}, the task evaluator
(amg_core.evaluate_hierarchy, Lanczos) reports kappa ~ 1, charged work 3 nnz(A_l) + 2 nnz(P_l) + n_L^3 versus n.
Theorem 2: cliques joined by bridges in a random tree with pins; block aggregation at the top, exact tree cycle below;
kappa(ZA) (dense eigenvalues) versus 4(1 + eta) / delta.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path('/data/workspace/FrontierAM/tasks/galerkin-amg/versions/v1/generation')))
from amg_core import evaluate_hierarchy  # noqa: E402

rng = np.random.default_rng(20261203)


def laplacian_from_edges(n, edges, pin_frac=0.05):
    A = np.zeros((n, n))
    for i, j in edges:
        w = 10 ** rng.uniform(-3, 3)
        A[i, j] -= w
        A[j, i] -= w
        A[i, i] += w
        A[j, j] += w
    pins = np.zeros(n)
    pins[rng.random(n) < pin_frac] = 1
    pins[rng.integers(n)] = 1
    A += np.diag(pins * 10 ** rng.uniform(-3, 1, size=n))
    return A


def random_tree(n):
    return [(i, int(rng.integers(i))) for i in range(1, n)]


def random_2tree(n):
    edges = [(0, 1), (1, 2), (0, 2)]
    for v in range(3, n):
        a, b = edges[int(rng.integers(len(edges)))]
        edges += [(v, a), (v, b)]
    return edges


def strip(w, m):
    idx = lambda r, c: r * m + c
    edges = []
    for r in range(w):
        for c in range(m):
            if c + 1 < m:
                edges.append((idx(r, c), idx(r, c + 1)))
            if r + 1 < w:
                edges.append((idx(r, c), idx(r + 1, c)))
    return edges


def is_swcddm(A, tol=1e-9):
    off = A - np.diag(np.diag(A))
    scale = np.abs(A).max()
    return bool(np.all(off <= tol * scale) and np.all(A.sum(axis=1) >= -tol * scale))


def harmonic_schedule(A, n_stop=1):
    """Greedy harmonic schedule; returns list of (P, perm, A_level) and the coarsest matrix."""
    levels = []
    cur = A.copy()
    while cur.shape[0] > n_stop:
        n = cur.shape[0]
        adj = (np.abs(cur) > 0) & ~np.eye(n, dtype=bool)
        deg = adj.sum(axis=1)
        F = []
        blocked = np.zeros(n, bool)
        for v in np.argsort(deg, kind='stable'):
            if not blocked[v] and len(F) < n - 1:
                F.append(int(v))
                blocked[v] = True
                blocked[adj[v]] = True
        F = np.array(sorted(F))
        C = np.array(sorted(set(range(n)) - set(F.tolist())))
        k = len(C)
        P = np.zeros((n, k))
        P[C, np.arange(k)] = 1
        P[np.ix_(F, np.arange(k))] = -cur[np.ix_(F, C)] / np.diag(cur)[F][:, None]
        Ac = P.T @ cur @ P
        schur = cur[np.ix_(C, C)] - cur[np.ix_(C, F)] @ np.diag(1 / np.diag(cur)[F]) @ cur[np.ix_(F, C)]
        assert np.allclose(Ac, schur, rtol=1e-10, atol=1e-12 * np.abs(cur).max()), 'Galerkin != Schur complement'
        perm = np.concatenate([C, F])
        levels.append((P, perm, cur))
        cur = 0.5 * (Ac + Ac.T)
    return levels, cur


def explicit_cycle(levels, coarsest):
    """Z from the model's recursion (gamma = 1, forward GS pre, its transpose post)."""
    Z = np.linalg.inv(coarsest)
    for P, perm, A in reversed(levels):
        n = A.shape[0]
        rank = np.empty(n, int)
        rank[perm] = np.arange(n)
        G = np.where(rank[None, :] <= rank[:, None], A, 0.0)
        I = np.eye(n)
        Ac = P.T @ A @ P
        Ec = np.eye(Ac.shape[0]) - Z @ Ac
        E = (I - np.linalg.solve(G.T, A)) @ (I - P @ (np.eye(Ac.shape[0]) - Ec) @ np.linalg.solve(Ac, P.T @ A)) \
            @ (I - np.linalg.solve(G, A))
        Z = (I - E) @ np.linalg.inv(A)
    return Z


def evaluator(A0, levels):
    data = {'num_levels': np.int64(len(levels))}
    meta = []
    for lv, (P, perm, _) in enumerate(levels):
        Pc = sp.csr_matrix(P)
        Pc.eliminate_zeros()
        data[f'P_{lv}_data'] = Pc.data
        data[f'P_{lv}_indices'] = Pc.indices.astype(np.int32)
        data[f'P_{lv}_indptr'] = Pc.indptr.astype(np.int32)
        data[f'P_{lv}_shape'] = np.array(P.shape, dtype=np.int64)
        data[f'perm_{lv}'] = perm.astype(np.int32)
        meta.append({'smoother': 'ssor', 'omega': 1.0, 'nu': 1, 'gamma': 1})
    data['meta_json'] = np.array(json.dumps({'levels': meta}))
    return evaluate_hierarchy(sp.csr_matrix(A0), data, n_coarse_max=24, gamma_max=None)


def work(levels, coarsest):
    w = coarsest.shape[0] ** 3
    for P, _, A in levels:
        w += 3 * int(np.count_nonzero(A)) + 2 * int(np.count_nonzero(P))
    return w


print('Theorem 1 mechanism (exact harmonic schedules)')
cases = [('tree', 1, lambda: (300, random_tree(300))), ('2-tree', 2, lambda: (200, random_2tree(200))),
         ('strip 3x80', 3, lambda: (240, strip(3, 80)))]
for name, tw, make in cases:
    for rep in range(3):
        n, edges = make()
        A = laplacian_from_edges(n, edges)
        assert is_swcddm(A)
        levels, coarsest = harmonic_schedule(A)
        swc = all(is_swcddm(Al) for _, _, Al in levels) and is_swcddm(coarsest)
        Z = explicit_cycle(levels, coarsest)
        dev = np.abs(Z @ A - np.eye(n)).max()
        ev = evaluator(A, levels)
        W = work(levels, coarsest)
        b = tw + 1
        print(f'  {name:10s} n={n} levels={len(levels):2d} n_L={coarsest.shape[0]} SWCDDM_kept={swc} '
              f'max|ZA-I|={dev:.1e} evaluator ok={ev["ok"]} kappa={ev["kappa"]:.6f} '
              f'work/n={W / n:6.2f} (264b^3={264 * b ** 3})')

print('Theorem 2 (bridge blocks)')
for rep in range(4):
    sizes = rng.integers(4, 13, size=int(rng.integers(6, 12)))
    starts = np.concatenate([[0], np.cumsum(sizes)])
    n = int(starts[-1])
    edges = []
    for bi, s in enumerate(sizes):
        nodes_b = range(starts[bi], starts[bi] + s)
        edges += [(i, j) for i in nodes_b for j in nodes_b if i < j]
    block = np.concatenate([[bi] * s for bi, s in enumerate(sizes)])
    for bi in range(1, len(sizes)):
        pa = int(rng.integers(bi))
        edges.append((int(starts[bi] + rng.integers(sizes[bi])), int(starts[pa] + rng.integers(sizes[pa]))))
    A = np.zeros((n, n))
    for i, j in edges:
        w = 10 ** rng.uniform(-1, 1) if block[i] == block[j] else 10 ** rng.uniform(-3, 1)
        A[i, j] -= w; A[j, i] -= w; A[i, i] += w; A[j, j] += w
    pins = np.where(rng.random(n) < 0.1, 10 ** rng.uniform(-2, 0, size=n), 0.0)
    pins[0] = max(pins[0], 0.1)
    A += np.diag(pins)
    W_off = -(A - np.diag(np.diag(A)))
    d_in = np.array([W_off[i, block == block[i]].sum() for i in range(n)])
    eta = float(np.max(np.diag(A) / d_in - 1))
    delta = 1.0
    for bi in range(len(sizes)):
        idx = np.where(block == bi)[0]
        Lb = np.diag(d_in[idx]) - W_off[np.ix_(idx, idx)]
        Dm = np.diag(1 / np.sqrt(d_in[idx]))
        delta = min(delta, float(np.sort(np.linalg.eigvalsh(Dm @ Lb @ Dm))[1]))
    P0 = np.zeros((n, len(sizes)))
    P0[np.arange(n), block] = 1
    A1 = P0.T @ A @ P0
    levels1, coarsest = harmonic_schedule(A1)
    Z1 = explicit_cycle(levels1, coarsest)
    assert np.abs(Z1 @ A1 - np.eye(len(sizes))).max() < 1e-8
    G = np.tril(A)
    I = np.eye(n)
    E = (I - np.linalg.solve(G.T, A)) @ (I - P0 @ np.linalg.solve(A1, P0.T @ A)) @ (I - np.linalg.solve(G, A))
    Z = (I - E) @ np.linalg.inv(A)
    ev = np.sort(np.real(np.linalg.eigvals(Z @ A)))
    kappa = ev[-1] / ev[0]
    print(f'  blocks={len(sizes):2d} n={n:3d} delta={delta:.3f} eta={eta:.3f} lambda(ZA) in [{ev[0]:.4f}, {ev[-1]:.4f}] '
          f'kappa={kappa:.3f} bound 4(1+eta)/delta={4 * (1 + eta) / delta:.3f} holds={kappa <= 4 * (1 + eta) / delta + 1e-9}')
