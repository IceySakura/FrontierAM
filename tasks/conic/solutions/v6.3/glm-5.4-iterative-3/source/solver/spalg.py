"""Sparse matrix with CSC + CSR views and fast products (numpy only)."""
import numpy as np


class SpMat:
    __slots__ = ("data", "indices", "indptr", "shape", "nnz", "col_of",
                 "indptr_r", "indices_csr", "data_csr", "col_csr", "_csr_built")

    def __init__(self, data, indices, indptr, shape):
        self.data = np.ascontiguousarray(data, dtype=np.float64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        self.shape = (int(shape[0]), int(shape[1]))
        self.nnz = self.data.size
        self.col_of = np.repeat(np.arange(self.shape[1], dtype=np.int32),
                                np.diff(self.indptr.astype(np.int64)))
        self._csr_built = False

    def _build_csr(self):
        if self._csr_built:
            return
        m = self.shape[0]
        counts = np.bincount(self.indices, minlength=m)
        self.indptr_r = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(counts, out=self.indptr_r[1:])
        order = np.argsort(self.indices, kind="stable")
        self.indices_csr = np.ascontiguousarray(self.col_of[order])
        self.data_csr = np.ascontiguousarray(self.data[order])
        self._csr_built = True

    def matvec(self, x):
        return np.bincount(self.indices, weights=self.data * x[self.col_of],
                           minlength=self.shape[0])

    def rmatvec(self, y):
        return np.bincount(self.col_of, weights=self.data * y[self.indices],
                           minlength=self.shape[1])

    def row_ranges(self):
        self._build_csr()
        return self.indptr_r, self.indices_csr, self.data_csr

    def col_slice_dense(self, cols):
        """Dense submatrix of the given columns (m x len(cols))."""
        out = np.zeros((self.shape[0], len(cols)))
        for k, j in enumerate(cols):
            st, en = self.indptr[j], self.indptr[j + 1]
            out[self.indices[st:en], k] = self.data[st:en]
        return out
