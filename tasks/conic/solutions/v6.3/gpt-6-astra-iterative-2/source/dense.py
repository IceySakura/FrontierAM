"""Equilibrated dense symmetric-indefinite KKT factorization."""
import numpy as np
from scipy import linalg


class DenseLDL:
    def factor(self, K, primal):
        a = K.toarray(order="F")
        n = len(a)
        scale = np.ones(n)
        for _ in range(3):
            largest = np.max(np.abs(a), axis=0)
            d = 1 / np.sqrt(np.where(largest > 1e-20, largest, 1.))
            a *= d[:, None]
            a *= d[None, :]
            scale *= d
        signs = np.where(np.diag(a) > 0., 1., -1.)
        signs[:primal] = 1.
        a[np.diag_indices(n)] += signs * 1e-13
        work = int(linalg.lapack.dsytrf_lwork(n, lower=1)[0])
        factor, pivots, info = linalg.lapack.dsytrf(a, lower=1, lwork=work, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError("Dense KKT factorization failed")
        self.factorization, self.pivots, self.scale = factor, pivots, scale

    def solve(self, rhs):
        b = np.asfortranarray((self.scale * rhs)[:, None])
        x, info = linalg.lapack.dsytrs(self.factorization, self.pivots, b, lower=1, overwrite_b=1)
        if info:
            raise np.linalg.LinAlgError("Dense KKT solve failed")
        return x[:, 0] * self.scale
