"""Sparse linear operator helpers built on numpy (no scipy.sparse needed at runtime).

Matrices are held in CSC (data, indices, indptr) plus a CSR copy for fast
row access and transposed products.
"""
import numpy as np


class SpMat:
    """CSC matrix with cached CSR (row-major) view."""

    def __init__(self, data, indices, indptr, shape, indices_csr=None, data_csr=None):
        self.data = np.ascontiguousarray(data, dtype=np.float64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        self.shape = (int(shape[0]), int(shape[1]))
        self.nnz = self.data.size
        m, n = self.shape
        # build CSR
        if indices_csr is None:
            counts = np.bincount(self.indices, minlength=m)
            self.indptr_r = np.zeros(m + 1, dtype=np.int64)
            np.cumsum(counts, out=self.indptr_r[1:])
            order = np.argsort(self.indices, kind="stable")
            self.indices_csr = self.indices[order].astype(np.int32, copy=False)
            self.data_csr = self.data[order]
            self.col_of = np.repeat(np.arange(n, dtype=np.int32), np.diff(self.indptr))
            self.col_csr = self.col_of[order]
        else:
            self.indices_csr = indices_csr
            self.data_csr = data_csr
        self.col_of = np.repeat(np.arange(n, dtype=np.int32), np.diff(self.indptr))

    def matvec(self, x):
        m = self.shape[0]
        out = np.bincount(self.indices, weights=self.data * x[self.col_of], minlength=m)
        return out

    def rmatvec(self, y):
        n = self.shape[1]
        out = np.bincount(self.col_of, weights=self.data * y[self.indices], minlength=n)
        return out

    def rows_matmat_dense(self, rows_idx, V):
        """(V.T)[rows_idx] @ ... not needed; provided for completeness."""
        raise NotImplementedError
