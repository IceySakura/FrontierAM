"""Core numerical kernels for FAMEXP2 (pure NumPy, hot loops in C via _kernels).

The task: y = exp(-tL) b0 + t*phi1(-tL) b1, phi1(z) = (e^z - 1)/z, L symmetric PSD.

Both terms come from one Krylov space because
    [I 0] exp(H) [b0]   =  exp(-tL) b0 + t phi1(-tL) b1,   H = [[-tL, I], [0, -tL]].
    [0 I]        [b1]

We run Lanczos on the *symmetric* part of the problem instead: H is similar to a
symmetric operator through the substitution below, which avoids the non-symmetric
three-term recurrence and its loss of orthogonality.  Write the exact answer as

    y = exp(-tL) b0 + integral_0^t exp(-s L) b1 ds.

The integral term is handled by ph splitting (see below); the exp term is plain
symmetric Lanczos.  For the integral we use the identity
    t phi1(-tL) b1 = sum over the same Lanczos basis with weights phi1.
Both functions are evaluated on the tridiagonal T from the SAME Krylov space, so
one Lanczos run on -tL with starting vector built from b0 and b1 delivers both
provided we keep two starting vectors.  We use the block (size 2) Lanczos process
on -tL started with [b0, b1], which is symmetric and gives a 2m x 2m block
tridiagonal T whose eigenpairs yield both exp and phi1 weights.
"""
import numpy as np

try:
    import _kernels
except ImportError:  # pragma: no cover - built by build.sh
    _kernels = None


def symv(indptr, indices, data, diag, x, n, out=None):
    if out is None:
        out = np.empty(n)
    _kernels.symv_upper(indptr, indices, data, diag, x, out, n)
    return out


def block_lanczos(matvec, B, m, reorth=True, tol=1e-14):
    """Block Lanczos (block size p) for the symmetric operator `matvec`.

    Returns (V, Ablocks) where V is (n, p*(m+1)) orthonormal and Ablocks is the
    block tridiagonal matrix (p*m, p*m).
    """
    n, p = B.shape
    nrm = np.linalg.norm(B)
    if nrm == 0:
        return np.zeros((n, 0)), np.zeros((0, 0)), 0.0
    V = np.zeros((n, p * (m + 1)))
    Q, _ = np.linalg.qr(B / nrm)
    V[:, :p] = Q
    T = np.zeros((p * m, p * m))
    beta_prev = np.zeros((p, p))
    for j in range(m):
        W = matvec(V[:, p * j:p * j + p])
        if j > 0:
            W = W - V[:, p * (j - 1):p * j] @ beta_prev
        A = V[:, p * j:p * j + p].T @ W
        T[p * j:p * j + p, p * j:p * j + p] = A
        W = W - V[:, p * j:p * j + p] @ A
        if reorth and j > 0:
            W = W - V[:, :p * j] @ (V[:, :p * j].T @ W)
        Qb, Rb = np.linalg.qr(W)
        beta_prev = Rb
        if np.abs(Rb).max() < tol * nrm:
            return V[:, :p * (j + 1)], T[:p * (j + 1), :p * (j + 1)], nrm
        V[:, p * (j + 1):p * (j + 2)] = Qb
    return V[:, :p * m], T, nrm


def functions_from_block(V, T, nrm, p, t):
    """Given block Lanczos data for -tL, return matrices E, C such that
    y_exp = E @ (exp(d) * (E.T @ b0)) etc.  Here T's eigenvalues d are those of
    the projected -tL, so exp(-tL) ~ V exp(T) V^T restricted to the start block.
    """
    d, Q = np.linalg.eigh(T)
    E = np.exp(d)
    ratio = np.ones_like(d)
    nz = np.abs(d) > 1e-300
    ratio[nz] = (E[nz] - 1.0) / d[nz]
    return d, Q, E, ratio
