"""Program-side check: can a direct solve fit inside the galerkin-amg budget? It cannot.

This is not frontier evidence and must not be used as any. A frontier entry is a theorem --
premises mapping to an objective and a resource as functions of the problem parameters -- and
measurements on 72 fixed instances cannot take part in a dominance comparison, which is pointwise
over the whole admissible domain. The sparse-direct entry on the frontier is LRT 1979, stated
asymptotically. This script was written while confusing the two, and is kept only for the one
question it does answer, which belongs to the program half.

The question: the budget is Gamma = 7.5 or 14.0, and plain sparse Cholesky has a factor of only
about 6 times nnz(A) on these matrices, so does a textbook direct method simply win? No. Written
in the form the task requires -- an independent set per level, ideal interpolation on the F rows,
a strict Galerkin product, down to n_L <= 24 -- exact elimination measures Gamma = 33 to 371, two
to fifty times over budget. The task charges 3 m_l per level, and an elimination tree is not a
level structure, so the separator system is paid for again at every level below it. That is the
task design working, not a hole in it.

kappa = 1 is checked numerically rather than assumed; the check is what caught an F-solve that
divided by the diagonal where A_ff was dense.

    .venv-ops/bin/python scripts/ops/check_direct_solver_budget.py [--verify N] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / 'tasks/galerkin-amg/versions/v3/generation'
CASES = ROOT / 'tasks/galerkin-amg/versions/v3/data/private/instances.json'


def independent_set(A: sp.csr_matrix) -> np.ndarray:
    """A maximal independent set, lowest degree first, so A_ff is diagonal and P stays sparse."""
    n = A.shape[0]
    blocked = np.zeros(n, bool)
    inF = np.zeros(n, bool)
    for i in np.argsort(np.diff(A.indptr)):
        if blocked[i]:
            continue
        inF[i] = True
        blocked[A.indices[A.indptr[i]:A.indptr[i + 1]]] = True
        blocked[i] = True
    return inF


def build(A: sp.csr_matrix, cap: int = 24, max_levels: int = 80):
    """Return (prolongators, work in task units, levels, coarsest size), or None if it stalls."""
    m0, Ps, work, splits = A.nnz, [], 0, []
    for _ in range(max_levels):
        if A.shape[0] <= cap:
            break
        A = A.tocsr()
        F = independent_set(A)
        C = ~F
        if C.sum() in (0, A.shape[0]):
            return None
        if F.sum() < 0.08 * A.shape[0]:
            # The Schur complements densify until no useful independent set is left and the
            # recursion stalls above the required n_L. Fall back to splitting by degree and
            # inverting the dense A_ff: still exact, still a strict Galerkin product, and it
            # terminates. P stops being sparse, which is where the cost goes.
            F = np.zeros(A.shape[0], bool)
            F[np.argsort(np.diff(A.indptr))[:A.shape[0] // 2]] = True
            C = ~F
        Aff = A[F][:, F]
        if F.sum() and np.count_nonzero(Aff.diagonal() <= 0):
            return None
        if Aff.nnz == F.sum():                       # diagonal: the cheap case
            Wm = sp.diags(-1.0 / Aff.diagonal()) @ A[F][:, C].tocsr()
        else:
            Wm = sp.csr_matrix(-np.linalg.solve(Aff.toarray(), A[F][:, C].toarray()))
        order = np.concatenate([np.flatnonzero(F), np.flatnonzero(C)])
        P = sp.vstack([Wm, sp.eye(C.sum(), format='csr')], format='csr')
        P = P[np.argsort(order)]                      # back to the original row order
        work += 3 * A.nnz + 2 * P.nnz
        Ps.append(P)
        splits.append((F.copy(), Aff.tocsc()))
        A = (A[C][:, C] + A[C][:, F] @ Wm).tocsr()
        A.eliminate_zeros()
    else:
        return None
    return Ps, splits, (work + A.shape[0] ** 2) / m0, len(Ps), A.shape[0]


def kappa_of_cycle(A0: sp.csr_matrix, Ps: list, splits: list) -> float:
    """kappa(Z A) for the exact two-level recursion: eliminate, solve the coarsest, back-substitute.

    With ideal interpolation and an exact coarse solve this is a direct method, so the spectrum
    should be a single eigenvalue at 1. Measured, not assumed.
    """
    mats = [A0]
    for P in Ps:
        mats.append((P.T @ mats[-1] @ P).tocsc())

    def solve(level, b):
        if level == len(Ps):
            return sp.linalg.spsolve(mats[level], b)
        A, P = mats[level].tocsr(), Ps[level]
        F, Aff = splits[level]
        x = np.zeros_like(b)
        x[F] = sp.linalg.spsolve(Aff, b[F]) if Aff.nnz > F.sum() else b[F] / Aff.diagonal()
        r = b - A @ x
        x = x + P @ solve(level + 1, P.T @ r)
        r = b - A @ x
        rf = sp.linalg.spsolve(Aff, r[F]) if Aff.nnz > F.sum() else r[F] / Aff.diagonal()
        x[F] = x[F] + rf
        return x

    n = A0.shape[0]
    rng = np.random.default_rng(0)
    V = rng.standard_normal((n, 12))
    ZA = np.column_stack([solve(0, A0 @ V[:, j]) for j in range(V.shape[1])])
    # On a Krylov sample, Z A = I means the columns come back unchanged.
    return float(np.max(np.abs(ZA - V)) / max(1.0, np.max(np.abs(V))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify', type=int, default=3, help='instances to check kappa = 1 on')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    sys.path.insert(0, str(GEN))
    import amg_core as core

    cases = json.loads(CASES.read_text())
    cases = cases if isinstance(cases, list) else cases.get('cases') or cases.get('instances')
    by, verified = {}, []
    for c in cases:
        if c['regime'] != 'lean':
            continue
        A = core.generate_instance(c)
        out = build(A)
        if out is None:
            by.setdefault(c['family'], []).append(None)
            continue
        Ps, splits, gamma, levels, nL = out
        by.setdefault(c['family'], []).append(gamma)
        if len(verified) < args.verify and c['scale_idx'] == 0:
            verified.append((c['id'], kappa_of_cycle(A.tocsr(), Ps, splits)))

    print('exact multilevel elimination, task units W_0 / nnz(A); budgets are 7.5 and 14.0\n')
    print(f"{'family':24s}{'min':>10s}{'median':>10s}{'max':>10s}")
    report = {}
    for fam, v in sorted(by.items()):
        g = sorted(x for x in v if x is not None)
        if not g:
            print(f'{fam:24s}    every instance stalled')
            continue
        report[fam] = {'min': g[0], 'median': g[len(g) // 2], 'max': g[-1], 'cases': len(g)}
        print(f'{fam:24s}{g[0]:10.1f}{g[len(g)//2]:10.1f}{g[-1]:10.1f}')
    print('\nkappa = 1 check, max relative deviation of Z A V from V:')
    for cid, dev in verified:
        print(f'  {cid:20s} {dev:.3e}   {"exact" if dev < 1e-8 else "NOT EXACT"}')
    if args.json:
        args.json.write_text(json.dumps({'gamma_by_family': report,
                                         'exactness_check': dict(verified)}, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
