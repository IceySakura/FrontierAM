"""The (H_0, H_1)-smooth instance class and the f(x) - f* measurement both halves are scored on.

Class (Lobanov, arXiv:2608.04884, Assumption 1): f is convex and ||grad^2 f(x)|| <= H_0 + H_1 (f(x) - f*).
Curvature is allowed to grow with the optimality gap, which strictly contains L-smoothness and
(L_0, L_1)-smoothness. The resource is coordinate-derivative calls: one call returns one grad_i f(x).

Instances are separable-in-the-ridge sums

    f(x) = (1/m) sum_j  cosh(a_j . x - b_j) - 1   +   (mu/2) ||x||^2 .

cosh is the honest choice here: phi'' = cosh = phi + 1, so the curvature of each term *is* its value plus
one, which is exactly the (H_0, H_1) mechanism. A logistic or Huber ridge would have bounded second
derivative and would quietly put the instance back in the plain L-smooth class, where the task's question
does not exist.

f* is not available in closed form, so it is solved to high precision once per instance by Newton's method
on the strongly convex objective (mu > 0 makes the Hessian uniformly positive definite); check_core.py
verifies the (H_0, H_1) inequality itself at random points and that the curvature genuinely varies.

The scale of b is what decides whether this is an (H_0, H_1) task at all, because it decides how deep in
the high-curvature region the starting point sits. Measured on one generator seed (d=20, m=40):

    b scale   gap at x0   curvature at x0 / at x*
      0.5       0.007          1.0x          <- the H_1 term never acts; plain L-smooth in disguise
      2.0       0.5            2.2x
      4.0      15.5           15.6x          <- the regime the class is about
      6.0     417            126x

So the families use b scales from about 3 to 6, and never the small end. The literature's own framing is
that an algorithm 'first leaves the large-gradient regime'; with a small b there is no such regime to
leave and the task silently measures something else.
"""
from __future__ import annotations

import numpy as np


class CoshRidgeSum:
    """f(x) = mean_j (cosh(a_j . x - b_j) - 1) + (mu/2)||x||^2, convex and (H_0, H_1)-smooth."""

    def __init__(self, a: np.ndarray, b: np.ndarray, mu: float):
        self.a = np.asarray(a, float)
        self.b = np.asarray(b, float)
        self.mu = float(mu)
        if self.mu <= 0:
            raise ValueError('mu must be positive: f* is solved by Newton and needs strong convexity')

    @property
    def dimension(self) -> int:
        return self.a.shape[1]

    def _t(self, x: np.ndarray) -> np.ndarray:
        return self.a @ x - self.b

    def value(self, x: np.ndarray) -> float:
        return float(np.mean(np.cosh(self._t(x)) - 1.0) + 0.5 * self.mu * float(x @ x))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return (np.sinh(self._t(x)) @ self.a) / len(self.b) + self.mu * x

    def partial(self, x: np.ndarray, i: int) -> float:
        """One coordinate derivative: the single oracle call the task meters."""
        return float(np.sinh(self._t(x)) @ self.a[:, i] / len(self.b) + self.mu * x[i])

    def hessian(self, x: np.ndarray) -> np.ndarray:
        w = np.cosh(self._t(x)) / len(self.b)
        return (self.a * w[:, None]).T @ self.a + self.mu * np.eye(self.dimension)

    def smoothness_constants(self) -> tuple[float, float]:
        """A valid (H_0, H_1) pair for this instance.

        grad^2 f = (1/m) sum_j cosh(t_j) a_j a_j^T + mu I, so ||grad^2 f(x)|| <= max_j ||a_j||^2 . (1/m)
        sum_j cosh(t_j) + mu, and (1/m) sum_j (cosh(t_j) - 1) <= f(x) gives (1/m) sum_j cosh(t_j) <=
        f(x) + 1 = (f(x) - f*) + f* + 1. Hence H_1 = max_j ||a_j||^2 and H_0 = H_1 (f* + 1) + mu.

        The bound has to be per row. Using ||A||_2^2 / m instead understates it whenever the rows are not
        aligned, and the first version of this file did exactly that: the declared H_1 came out at 0.049
        while the measured top curvature reached 1.74, and check_core caught it on the first run.
        """
        h1 = float(np.max(np.einsum('ij,ij->i', self.a, self.a)))
        return h1 * (self.minimum()[1] + 1.0) + self.mu, h1

    def minimum(self, tol: float = 1e-14, iterations: int = 200) -> tuple[np.ndarray, float]:
        """(x*, f*) by damped Newton; cached. Strong convexity makes this unique and fast."""
        if getattr(self, '_min', None) is None:
            x = np.zeros(self.dimension)
            for _ in range(iterations):
                g = self.gradient(x)
                if float(np.linalg.norm(g)) <= tol * (1.0 + abs(self.value(x))):
                    break
                step = np.linalg.solve(self.hessian(x), g)
                t, f0 = 1.0, self.value(x)
                while t > 1e-12 and self.value(x - t * step) > f0:   # backtracking keeps cosh in range
                    t *= 0.5
                x = x - t * step
            self._min = (x, self.value(x))
        return self._min
