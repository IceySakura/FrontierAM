"""Rank-1 lattice rules and composite tensor Gauss-Legendre rules on [0,1]^d."""
import numpy as np

# Generating vector of the extensible rank-1 lattice of Kuo et al.
# (kuo.lattice-33002-1024-1048576, s=9125, product-and-order dependent figure of merit).
GENVEC = (
    1, 182667, 213731, 255351, 96013, 116671, 479315, 424089, 271103, 464421,
    124483, 230887, 392877, 162965, 109125, 168491, 216103, 5613, 207895, 506745,
    387915, 516672, 462206, 1757, 299490, 462414, 314987, 498422, 527043, 47525,
    186614, 8347, 297933, 524702, 362365, 143978, 70729, 174361, 162178, 436042,
    291628, 412700, 311316, 210884, 11514, 47574, 149283, 12279, 183052, 314461,
    419928, 342182, 372429, 189119, 50024, 311065, 391953, 180049, 12055, 450541,
    56400, 263184, 290553, 285116,
)


def _genvec(d, seed):
    if d <= len(GENVEC):
        return np.array(GENVEC[:d], dtype=np.int64)
    extra = np.random.default_rng(seed).integers(1, 1 << 20, d - len(GENVEC))
    return np.array(list(GENVEC) + [int(v) | 1 for v in extra], dtype=np.int64)


def lattice(d, n, seed=0):
    """Randomly shifted rank-1 lattice rule nodes, shape (n, d), inside [0, 1)."""
    z = _genvec(d, seed)
    k = np.arange(n, dtype=np.int64)
    P = ((np.multiply.outer(k, z) % n).astype(np.float64) / n)
    shift = np.random.default_rng(seed * 1103515245 + 12345).random(d)
    P += shift
    P -= np.floor(P)
    return P


_GL_CACHE = {}


def gauss_legendre(p):
    """Nodes and weights of the p-point Gauss-Legendre rule on [0, 1]."""
    r = _GL_CACHE.get(p)
    if r is None:
        x, w = np.polynomial.legendre.leggauss(p)
        r = (0.5 * (x + 1.0), 0.5 * w)
        _GL_CACHE[p] = r
    return r


def composite_1d(n_cells, p, breaks=None):
    """Nodes and weights of a composite p-point Gauss rule on n_cells equal cells of [0,1]."""
    if breaks is None:
        breaks = np.linspace(0.0, 1.0, n_cells + 1)
    x, w = gauss_legendre(p)
    a = breaks[:-1][:, None]
    b = breaks[1:][:, None]
    nodes = (a + (b - a) * x[None, :]).ravel()
    weights = ((b - a) * w[None, :]).ravel()
    return nodes, weights
