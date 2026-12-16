"""Dense symmetric eigen-decomposition helpers used by the fallback path."""
import numpy as np


def dense_phi1(L_dense, t, b0, b1):
    """Reference-quality result from a dense symmetric eigendecomposition.

    y = exp(-tL) b0 + t*phi1(-tL) b1, with phi1(z) = (e^z - 1)/z.
    Both terms use the same spectral basis, so only one decomposition is paid.
    """
    w, Q = np.linalg.eigh(L_dense)
    x = t * w
    ex = np.exp(-x)
    # (1 - e^-x)/x, with the removable singularity at x = 0 filled in.
    ratio = np.ones_like(x)
    nz = x > 1e-300
    ratio[nz] = (1.0 - ex[nz]) / x[nz]
    return Q @ (ex * (Q.T @ b0) + (t * ratio) * (Q.T @ b1)), w
