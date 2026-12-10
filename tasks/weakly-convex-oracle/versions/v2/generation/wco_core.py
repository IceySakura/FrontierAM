"""The weakly convex instance class and the Moreau-envelope measurement both halves are scored on.

Class F(G, rho, Delta) (arXiv:2608.03246v1, Assumption 1): f is rho-weakly convex (f + rho/2 ||.||^2 is
convex), G-Lipschitz, and f(0) - inf f <= Delta. A point x is eps-stationary when ||grad f_{1/(2rho)}(x)||
<= eps, where f_{1/(2rho)}(x) = min_z f(z) + rho ||x - z||^2.

Instances are a pointwise maximum of smooth pieces over a convex coercive floor

    f(x) = max{ gamma (sqrt(1 + ||x||^2) - 1),
                max_i  a_i . x + b_i - s_i (sqrt(1 + ||x - v_i||^2) - 1) },      0 <= s_i <= rho,

which is rho-weakly convex (each piece has Hessian >= -s_i I, and a max of rho-weakly convex functions is
rho-weakly convex) and Lipschitz with constant at most max(gamma, max_i ||a_i|| + s_i). The pseudo-Huber term
is what keeps the nonconvexity bounded *and* Lipschitz at the same time: a concave quadratic would be weakly
convex but not Lipschitz.

The floor is not decoration. Without it the concave pieces outrun the affine ones in any direction u with
a_i . u < s_i for every i, f is unbounded below, and condition 3 of the class fails: there is no Delta, every
descent method runs off to -infinity, and the Moreau gradient never falls. Taking gamma > max_i (||a_i|| +
s_i) makes the floor dominate far out, so f >= 0 everywhere and Delta := f(0) is a valid initial gap.

The proximal subproblem min_z f(z) + rho ||x - z||^2 is rho-strongly convex for any f in the class, so it has
a unique solution and the measurement is well posed; it is solved here as a smooth strongly convex problem in
(z, t) by the softmax-smoothed epigraph form, refined by exact bundle steps.
"""
from __future__ import annotations

import numpy as np


class WeaklyConvexMax:
    """The max of a convex coercive floor and k concave-corrected affine pieces (see the module docstring).

    Stored as k+1 pieces in one array: row 0 is the floor (a = 0, b = gamma, v = 0, s = -gamma), the rest are
    the nonconvex pieces. Writing the floor gamma(sqrt(1+||x||^2) - 1) as b + (-s)(sqrt(1+||x-v||^2) - 1) with
    s = -gamma keeps one code path; s < 0 is a convex piece, 0 <= s <= rho a rho-weakly convex one.
    """

    def __init__(self, a: np.ndarray, b: np.ndarray, v: np.ndarray, s: np.ndarray, rho: float, gamma: float):
        a, b, v, s = (np.asarray(t, float) for t in (a, b, v, s))
        if s.max(initial=0.0) > rho + 1e-12:
            raise ValueError('a piece is more concave than rho allows')
        floor_needed = float(np.max(np.linalg.norm(a, axis=1) + s)) if len(a) else 0.0
        if gamma <= floor_needed:
            raise ValueError(f'gamma={gamma} does not dominate the pieces ({floor_needed}); f is unbounded below')
        self.a = np.vstack([np.zeros((1, a.shape[1])), a])
        self.b = np.concatenate([[0.0], b])
        self.v = np.vstack([np.zeros((1, a.shape[1])), v])
        self.s = np.concatenate([[-float(gamma)], s])
        self.rho, self.gamma = float(rho), float(gamma)

    @property
    def dimension(self) -> int:
        return self.a.shape[1]

    def pieces(self, x: np.ndarray) -> np.ndarray:
        diff = x[None, :] - self.v
        return self.a @ x + self.b - self.s * (np.sqrt(1.0 + np.einsum('ij,ij->i', diff, diff)) - 1.0)

    def value(self, x: np.ndarray) -> float:
        return float(self.pieces(x).max())

    def piece_gradients(self, x: np.ndarray) -> np.ndarray:
        diff = x[None, :] - self.v
        scale = self.s / np.sqrt(1.0 + np.einsum('ij,ij->i', diff, diff))
        return self.a - scale[:, None] * diff

    def subgradient(self, x: np.ndarray) -> np.ndarray:
        """One element of the Clarke subdifferential: the gradient of an active piece."""
        return self.piece_gradients(x)[int(np.argmax(self.pieces(x)))]

    def lipschitz_bound(self) -> float:
        return float(np.max(np.linalg.norm(self.a, axis=1) + np.abs(self.s)))

    def initial_gap(self) -> float:
        """f(0) - inf f <= f(0), because the floor is nonnegative and f >= floor."""
        return self.value(np.zeros(self.dimension))


def moreau(f: WeaklyConvexMax, x: np.ndarray, *, iterations: int = 4000, tol: float = 1e-12) -> dict:
    """min_z f(z) + rho ||x - z||^2, which is rho-strongly convex. Returns the value, the prox point and
    ||grad f_{1/(2 rho)}(x)|| = 2 rho ||x - z_hat||.

    Solved on the dual of the max: phi(w) = min_z sum_i w_i g_i(z) + rho||x - z||^2 over the simplex is the
    concave dual, but the pieces are not quadratic, so this instead runs an accelerated proximal step on the
    softmax smoothing with a shrinking temperature and finishes with exact subgradient steps at a fixed
    1/(2 rho k) schedule, which is the textbook rate for a rho-strongly convex nonsmooth objective.
    """
    rho = f.rho
    z = x.copy()
    best_z, best_val = z.copy(), f.value(z) + rho * float(np.dot(x - z, x - z))

    # Phase 1: softmax smoothing, temperature annealed; each stage is smooth and strongly convex.
    for stage in range(12):
        temperature = max(1e-9, (0.5 ** stage) * max(1.0, abs(best_val)))
        step = 1.0 / (2.0 * rho + f.lipschitz_bound() ** 2 / temperature)
        for _ in range(iterations // 12):
            pieces = f.pieces(z)
            shifted = (pieces - pieces.max()) / temperature
            weights = np.exp(shifted)
            weights /= weights.sum()
            grad = weights @ f.piece_gradients(z) + 2.0 * rho * (z - x)
            z_next = z - step * grad
            if np.linalg.norm(z_next - z) <= tol * (1.0 + np.linalg.norm(z)):
                z = z_next
                break
            z = z_next
        value = f.value(z) + rho * float(np.dot(x - z, x - z))
        if value < best_val:
            best_z, best_val = z.copy(), value

    # Phase 2: exact subgradient steps on the rho-strongly convex objective, 1/(2 rho k).
    z = best_z.copy()
    for k in range(1, iterations + 1):
        grad = f.subgradient(z) + 2.0 * rho * (z - x)
        z = z - grad / (2.0 * rho * k)
        value = f.value(z) + rho * float(np.dot(x - z, x - z))
        if value < best_val:
            best_z, best_val = z.copy(), value

    gap = x - best_z
    grad_norm = 2.0 * rho * float(np.linalg.norm(gap))
    # best_z starts at x, so a prox solve that cannot resolve the displacement returns x itself and
    # reports exactly zero -- the best possible score, from a measurement that produced no digits.
    # Near a stationary point the Moreau gradient tends to the minimum-norm Clarke subgradient, so
    # that is what the floor is replaced with: small where x really is nearly stationary, large
    # where the solve genuinely failed, and never a free perfect score.
    floored = grad_norm <= 0.0
    if floored:
        grad_norm = min_norm_subgradient(f, x)
    return {'envelope': best_val, 'prox_point': best_z, 'grad_norm': grad_norm, 'floored': floored}


def min_norm_subgradient(f: WeaklyConvexMax, x: np.ndarray, *, tol: float = 1e-7,
                         iterations: int = 20000) -> float:
    """Distance from the origin to the Clarke subdifferential of f at x.

    For a max of smooth pieces that set is the convex hull of the gradients of the active pieces,
    so this is a min-norm-point problem on a simplex with at most m vertices; Frank-Wolfe is enough
    for the two or three digits the floor needs.
    """
    pieces = f.pieces(x)
    active = f.piece_gradients(x)[pieces >= pieces.max() - tol]
    if len(active) == 1:
        return float(np.linalg.norm(active[0]))
    w = np.full(len(active), 1.0 / len(active))
    for k in range(1, iterations + 1):
        y = w @ active
        j = int(np.argmin(active @ y))
        step = 2.0 / (k + 2.0)
        w *= 1.0 - step
        w[j] += step
    return float(np.linalg.norm(w @ active))
