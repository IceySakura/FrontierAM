"""Reusable sparse LDL factorization backed by the local C implementation."""
import numpy as np
from scipy import sparse
from kernels import library


class LDL:
    def __init__(self, K):
        from scipy.sparse.linalg import splu
        self.lib = library()
        self.ptr = None
        lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                  options={"Equil": False})
        self.fill = lu.nnz
        self.order = np.argsort(lu.perm_c)
        self.n = K.shape[0]
        tagged = K.copy()
        tagged.data = np.arange(K.nnz, dtype=np.int64)
        U = sparse.triu(tagged[self.order][:, self.order], format="csc")
        U.sort_indices()
        self.mapping = U.data
        self.kap, self.kai = K.indptr, K.indices
        self.ap = np.asarray(U.indptr, dtype=np.int32)
        self.ai = np.asarray(U.indices, dtype=np.int32)
        self.cols = np.repeat(np.arange(self.n), np.diff(self.ap))
        self.ptr = self.lib.ldl_create(self.n, self.ap, self.ai)
        if not self.ptr:
            raise MemoryError("LDL fill limit exceeded")
        self.factor(K)

    def factor(self, K):
        if K.nnz != len(self.kai) or not np.array_equal(K.indices, self.kai) or not np.array_equal(K.indptr, self.kap):
            raise ValueError("Changing KKT sparsity")
        diag = K.diagonal()[self.order]
        self.scale = 1 / np.sqrt(np.maximum(np.abs(diag), 1.))
        sign = np.where(diag < 0., -1., 1.)
        data = K.data[self.mapping] * self.scale[self.ai] * self.scale[self.cols]
        status = self.lib.ldl_numeric(self.ptr, self.ap, self.ai, data, sign, 1e-15, 1e-13)
        if status < 0:
            raise np.linalg.LinAlgError("Nonfinite sparse LDL pivot")

    def solve(self, rhs):
        x = np.asarray(rhs[self.order] * self.scale, dtype=np.float64)
        self.lib.ldl_solve(self.ptr, x)
        out = np.empty_like(x)
        out[self.order] = x * self.scale
        return out

    def __del__(self):
        if self.ptr:
            self.lib.ldl_destroy(self.ptr)
            self.ptr = None
