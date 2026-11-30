"""Independent groups of scrambled binary (0,m,s) nets, s <= 3."""

from functools import lru_cache

import numpy as np


_BITS = 50
_UNIT = 2.**-_BITS


@lru_cache(maxsize=32)
def _rows(m):
    increasing = [1 << j for j in range(m)]
    decreasing = increasing[::-1]
    pascal = [sum(1 << i for i in range(m) if (i & j) == j) for j in range(m)]
    return np.array([increasing,decreasing,pascal], dtype=np.int64)


def _matrix(rng, m, axis):
    base = _rows(m)[axis]
    p = 1 << np.arange(m)
    rr = rng.integers(0,1 << m,size=_BITS,dtype=np.int64)
    rr[:m] = (rr[:m] & (p-1)) | p
    # Apply a lower triangular binary linear scramble to the digit rows.
    r = ((rr[:,None] & p[None,:]) != 0).astype(np.int64)
    rows = np.bitwise_xor.reduce(r*base[None,:], axis=1)
    msk = ((rows[:,None] & p[None,:]) != 0).astype(np.int64)
    return msk.T @ (1 << np.arange(_BITS-1,-1,-1,dtype=np.int64))


def grouped(rng, n, d, group=3):
    """Uniform marginals and dimension-free L2 amplification at most four.

    Each group is independently shuffled before its rows are joined. The
    common permutation of all rows is immaterial to a block average.
    """
    if n <= 1 or d == 0:
        return rng.random((n,d))
    if n & (n-1):
        raise ValueError("grouped nets are dyadic")
    m = n.bit_length()-1
    out = np.empty((n,d))
    for i in range(0,d,group):
        g = min(d-i,group)
        mat = np.column_stack([_matrix(rng,m,ax) for ax in range(g)])
        shift = rng.integers(0,1 << _BITS,size=g,dtype=np.int64)
        block = np.zeros((n,g),dtype=np.int64)
        for j in range(m):
            h = 1 << j
            block[h:2*h] = block[:h] ^ mat[j]
        block ^= shift
        block = block[rng.permutation(n)]
        x = (block+rng.random((n,g)))*_UNIT
        out[:,i:i+g] = np.minimum(x,np.nextafter(1.,0.))
    return out
