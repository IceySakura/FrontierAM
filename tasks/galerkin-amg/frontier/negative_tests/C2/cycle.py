"""Symmetric Galerkin V-cycle, short A-inner-product Ritz estimate, and v3 I/O."""
import json

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


def load(inp):
    with np.load(inp, allow_pickle=False) as z:
        A = sp.csr_matrix((z['A_data'], z['A_indices'], z['A_indptr']), shape=tuple(z['A_shape']))
        return A, int(z['n_coarse_max']), float(z['gamma_max'])


class Cycle:
    def __init__(self, A, cap, budget, prolongator):
        self.A = A
        self.levels = []
        for shrink in (5, 9, 17, 33):
            self.levels.clear()
            M = A
            while M.shape[0] > cap:
                P, cert = prolongator(M, max(cap, M.shape[0] // shrink))
                P = P.tocsr()
                P.sum_duplicates()
                P.eliminate_zeros()
                P.sort_indices()
                PT = P.T.tocsr()
                d = 1./M.diagonal()
                bound = float(max(d*np.asarray(abs(M).sum(axis=1)).ravel()))
                self.levels.append((M, P, PT, d, bound, cert))
                G = PT @ M @ P
                M = ((G + G.T)*0.5).tocsr()
                M.eliminate_zeros()
                M.sort_indices()
            self.work = M.shape[0]**2 + sum(3*B.nnz + 2*P.nnz for B, P, *_ in self.levels)
            if self.work <= budget*A.nnz:
                break
        else:
            raise ValueError('no feasible coarsening ratio')
        self.chol = la.cho_factor(M.toarray(), lower=True)
        self.nu = np.ones(len(self.levels), dtype=int)
        for _ in range(2):
            for i, (B, *_) in enumerate(self.levels):
                if self.work + 2*B.nnz <= budget*A.nnz:
                    self.work += 2*B.nnz
                    self.nu[i] += 1
        self.shrink = shrink

    def weights(self, eta):
        return [(eta[0] if i == 0 else eta[1])/lv[4] for i, lv in enumerate(self.levels)]

    def operator(self, eta):
        diagonals = [w*lv[3] for w, lv in zip(self.weights(eta), self.levels)]

        def rec(i, r):
            if i == len(self.levels):
                return la.cho_solve(self.chol, r)
            A, P, PT, *_ = self.levels[i]
            d = diagonals[i]
            x = d*r
            for _ in range(self.nu[i]-1):
                x += d*(r-A@x)
            x += P @ rec(i+1, PT @ (r-A@x))
            for _ in range(self.nu[i]):
                x += d*(r-A@x)
            return x
        return lambda r: rec(0, r)

    def ritz(self, eta, steps=14):
        # Identical starting vector for all candidates. Project ZA onto its
        # Krylov space in the A metric (not Euclidean Lanczos on nonsymmetric ZA).
        A = self.A
        apply = self.operator(eta)
        v = np.random.default_rng(907).standard_normal(A.shape[0])
        v /= np.sqrt(v @ (A @ v))
        V, AV = [], []
        alpha, beta = [], []
        for j in range(steps):
            av = A @ v
            V.append(v)
            AV.append(av)
            z = apply(av)
            alpha.append(float(av @ z))
            if j == steps-1:
                break
            z -= alpha[-1]*v
            if j:
                z -= beta[-1]*V[j-1]
            for _ in range(2):
                for vi, avi in zip(V, AV):
                    z -= (avi @ z)*vi
            norm_sq = float(z @ (A @ z))
            if norm_sq <= 1e-26:
                break
            beta.append(np.sqrt(norm_sq))
            v = z / beta[-1]
        vals = la.eigvalsh_tridiagonal(alpha, beta)
        if vals[0] <= 0 or not np.isfinite(vals).all():
            raise ValueError('invalid trial Ritz spectrum')
        return float(vals[-1]/vals[0])

    def save(self, out, eta):
        levels = [dict(smoother='jacobi', omega=w, nu=int(nu), gamma=1, poly=[1.])
                  for w, nu in zip(self.weights(eta), self.nu)]
        arrays = dict(num_levels=np.int64(len(levels)), meta_json=np.array(json.dumps({'levels': levels})))
        for i, (_, P, *_) in enumerate(self.levels):
            for key in ('data', 'indices', 'indptr', 'shape'):
                arrays[f'P_{i}_{key}'] = np.asarray(getattr(P, key))
        np.savez(out, **arrays)
