"""Author's independent check of galerkin-amg v2 trial theorem R2: HeaviestRoot / RootCycle re-implemented from the
THEORY.md pseudocode (no candidate code), run on planar SWCDDM matrices and on the task's own families, and verified
with the official evaluator (VerifiedGalerkinAMG, estimate_kappa_lanczos). Checks the claims of (3): strict Galerkin,
n_L = 1, W_0 <= 57 nnz(A_0), SPD cycle, and kappa(ZA) <= 2 n^8."""
import json
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, 'tasks/galerkin-amg/versions/v2/generation')
from amg_core import (SmootherSpec, VerifiedGalerkinAMG, canonicalize_csr,  # noqa: E402
                      estimate_kappa_lanczos, generate_instance, verify_swcddm)


def heaviest_root(A, degree_cap=31):
    """Section 4 pseudocode: every vertex of degree <= cap picks its heaviest incident edge or ground pin;
    the dependency graph is a forest, two-colour it and keep the larger class as F."""
    n = A.shape[0]
    A = A.tocsr()
    diag = A.diagonal()
    pin = np.asarray(A.sum(axis=1)).ravel()
    deg = np.diff(A.indptr) - 1
    root = -np.ones(n, dtype=np.int64)  # -1 = ground / unassigned
    eligible = deg <= degree_cap
    for i in range(n):
        if not eligible[i]:
            continue
        best, best_j = pin[i], -1  # ground pin competes as an edge
        for p in range(A.indptr[i], A.indptr[i + 1]):
            j, w = A.indices[p], -A.data[p]
            if j != i and w > best + 1e-300:
                best, best_j = w, j
        root[i] = best_j
    # forest on eligible vertices with edges {i, root[i]} when root[i] is eligible; two-colour each component
    adj = {i: [] for i in range(n) if eligible[i]}
    for i in list(adj):
        j = root[i]
        if j >= 0 and eligible[j]:
            adj[i].append(j)
            adj[j].append(i)
    colour = {}
    F = []
    for s in adj:
        if s in colour:
            continue
        comp, stack = [], [(s, 0)]
        colour[s] = 0
        while stack:
            u, c = stack.pop()
            comp.append((u, c))
            for v in adj[u]:
                if v not in colour:
                    colour[v] = 1 - c
                    stack.append((v, 1 - c))
        side = [u for u, c in comp if c == 0]
        other = [u for u, c in comp if c == 1]
        F += side if len(side) >= len(other) else other
    F = sorted(F)
    if len(F) == n:
        F = F[1:]
    Fset = set(F)
    C = [i for i in range(n) if i not in Fset]
    cof = {c: a for a, c in enumerate(C)}
    rows, cols, vals = [], [], []
    for a, c in enumerate(C):
        rows.append(c); cols.append(a); vals.append(1.0)
    for i in F:
        j = root[i]
        if j >= 0 and j in cof:  # anchor must be coarse: follow the root chain one step inside the star
            rows.append(i); cols.append(cof[j]); vals.append(1.0)
        elif j >= 0:
            k = root[j]
            if k >= 0 and k in cof:
                rows.append(i); cols.append(cof[k]); vals.append(1.0)
    P = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(C)))
    order = np.array(C + F, dtype=np.int32)   # C before F
    perm = np.empty(n, dtype=np.int32)
    perm[:] = order
    return P, perm


def root_cycle(A0, k0=24, max_levels=40):
    A, Ps, perms = canonicalize_csr(A0), [], []
    for _ in range(max_levels):
        if A.shape[0] <= k0:
            break
        P, perm = heaviest_root(A)
        if P.shape[1] >= A.shape[0] or P.shape[1] < 1:
            break
        Ps.append(P)
        perms.append(perm)
        A = canonicalize_csr((P.T @ A @ P).tocsr())
    return Ps, perms


def check(name, A, c_label):
    n = A.shape[0]
    health = verify_swcddm(A, name)
    Ps, perms = root_cycle(A)
    sm = [SmootherSpec(kind='ssor', nu=1, omega=1.0, perm=p) for p in perms]
    amg = VerifiedGalerkinAMG(A, Ps, sm, [1] * len(Ps), n_coarse_max=24, gamma_max=None)
    lmin, lmax, kappa = estimate_kappa_lanczos(amg.A_list[0], amg.apply, max_iters=200, tol=1e-3, seed=12345)
    print(f'{name:26s} n={n:5d} nnz={A.nnz:6d} sdd_frac={health["sdd_frac"]} levels={len(Ps)} n_L={amg.A_list[-1].shape[0]:3d} '
          f'W0/nnz={amg.cycle_complexity:7.3f} (claim <= 57) kappa={kappa:11.3e} log10={np.log10(max(kappa, 1)):.3f} '
          f'(claim <= 2n^8 = {2.0 * float(n) ** 8:.2e}) [{c_label}]', flush=True)


rng = np.random.default_rng(4)
for n_side, c in ((24, 1), (32, 3), (40, 3)):
    n = n_side * n_side
    rows, cols, w = [], [], []
    for i in range(n_side):
        for j in range(n_side):
            u = i * n_side + j
            for di, dj in ((0, 1), (1, 0)):
                a, b = i + di, j + dj
                if a < n_side and b < n_side:
                    rows.append(u); cols.append(a * n_side + b)
                    w.append(float(10.0 ** rng.uniform(0.0, c * np.log10(n))))
    W = sp.coo_matrix((w, (rows, cols)), shape=(n, n))
    W = (W + W.T).tocsr()
    pin = np.zeros(n); pin[0] = 1.0
    A = sp.csr_matrix(sp.diags(np.asarray(W.sum(axis=1)).ravel() + pin) - W)
    check(f'planar-grid{n_side}-c{c}', canonicalize_csr(A), f'planar, contrast ~ n^{c}')

for spec in json.load(open('tasks/galerkin-amg/versions/v2/data/samples/instances.json'))['instances'][:4]:
    check(spec['id'], canonicalize_csr(generate_instance(spec)), spec['family'])
