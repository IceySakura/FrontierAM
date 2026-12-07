"""EN26 §§5–7: full-space volumetric+log barrier, deterministic dense Newton."""
import math

import numpy as np


LAM = 2.0**-10
GAMMA = 2.0**-28
TAU = LAM * math.sqrt(GAMMA) / 16


def log_delta(n):
    return -20 * (100 * math.log(2) + math.log(n + 1))


class Barrier:
    def __init__(self, n):
        self.n = n
        self.V = np.empty((0, n))
        self.rho = np.empty(0)
        # None is the identity J, not a projection out of the all-ones direction.
        self.J = None
        self.x = np.zeros(n)
        self.Hinv = 0.5 * np.eye(n)  # initial cube, exact center
        self.newton_steps = 0

    def lift(self, x):
        return x if self.J is None else self.J @ x

    def data(self, x):
        z = self.lift(x)
        s = self.rho - self.V @ z
        if np.any(np.abs(z) >= 1) or np.any(s <= 0):
            raise ArithmeticError("nonpositive barrier slack")
        # Signed coordinate scalings of the original cube rows ±e_i.
        p, q = 1 / (1 - z), -1 / (1 + z)
        L = self.V / s[:, None]
        d2 = p**2 + q**2
        H = L.T @ L
        H.flat[::self.n + 1] += d2
        Hi = np.linalg.inv(H)
        R = L @ Hi
        ell = np.einsum("ij,ij->i", R, L)
        d3 = p**3 + q**3
        g = d3 * Hi.diagonal() + LAM * (p + q) + L.T @ (ell + LAM)
        J = self.J
        HS = H if J is None else J.T @ H @ J
        gs = g if J is None else J.T @ g
        return (s, L, p, q, d2, d3, R, ell, Hi), HS, gs

    def hessian(self, aux):
        # Eq. (11): A' [3 Diag(ell) - 2(Pi o Pi) + lambda I] A.
        # Algebraically expand the paired diagonal cube rows; no approximation.
        _, L, p, q, d2, d3, R, ell, Hi = aux
        T = L.T @ ((3 * ell + LAM)[:, None] * L)
        T.flat[::self.n + 1] += 3*(p**4 + q**4)*Hi.diagonal() + LAM*d2
        cross = d3[:, None] * ((R.T**2) @ L)
        T -= 2*((Hi**2) * d3[:, None] * d3 + cross + cross.T)
        # Fixed-size algebraic summands keep peak memory below O(#rows²).
        for start in range(0, len(L), 128):
            B = slice(start, start+128)
            T -= 2 * L[B].T @ (((R[B] @ L.T)**2) @ L)
        return T if self.J is None else self.J.T @ T @ self.J

    def center(self, check, penalty=None):
        while True:
            check()
            aux, H, g = self.data(self.x)
            if penalty is None:
                K, tol = H, TAU
            else:
                weight, P = penalty
                K, tol = H + (weight/LAM)*P, TAU/8
                g = g + weight*(P @ self.x)
            residual2 = float(g @ np.linalg.solve(K, g))
            if not math.isfinite(residual2) or residual2 < 0:
                raise ArithmeticError("invalid center residual")
            if residual2 <= tol**2:
                self.Hinv = aux[-1]
                return aux
            T = self.hessian(aux)
            if penalty is not None:
                T += weight*P
            self.x = self.x - np.linalg.solve(T, g)
            self.newton_steps += 1

    def wide(self, b, check):
        # Full-space inverse even after contraction. Never construct δ in float.
        d = float(b @ self.Hinv @ b)
        if not math.isfinite(d) or d <= 0:
            raise ArithmeticError("unresolved full-space inverse width")
        v = math.sqrt(d / GAMMA)
        if math.log(v) < log_delta(self.n):
            return False
        self.V = np.vstack((self.V, b))
        self.rho = np.append(self.rho, v + b @ self.lift(self.x))
        self.center(check)
        return True

    def contract(self, Jnew, check):
        # §7 / Alg. 1 uses the incoming basis/center for every penalized phase.
        T = Jnew if self.J is None else self.J.T @ Jnew
        P = np.eye(len(self.x)) - T @ T.T
        theta0 = 1 / (64 * math.sqrt(400/LAM))
        tol = TAU/(32*(3 + LAM))
        kappa = math.log(TAU/(8*self.n))
        while True:
            weight = math.exp(kappa)
            aux = self.center(check, (weight, P))
            u = -(P @ self.x)
            Ju = self.lift(u)
            # Alg. 3: HS at x, NOT at xbar. Keep x on rejection.
            if np.dot(aux[4], Ju**2) + np.linalg.norm(aux[1] @ Ju)**2 <= tol**2:
                self.x = T.T @ (self.x + u)
                self.J = Jnew
                aux, H, g = self.data(self.x)
                if g @ np.linalg.solve(H, g) > TAU**2:
                    raise ArithmeticError("contraction failed center certification")
                self.Hinv = aux[-1]
                return
            mu = math.exp(kappa/2)*np.linalg.norm(u)
            kappa += math.log1p(theta0/max(1., mu))

    def certificate_weights(self, norm_creation, current_sigma):
        # Lemmas 15–16. Zero-projected rows remain in geometry but not the certificate.
        aux, H, g = self.data(self.x)
        s, L, *rest = aux
        ell = rest[-2]
        d = np.linalg.solve(H, g)
        phi = (ell + LAM - L @ self.lift(d)) / s
        keep = current_sigma > 0
        if not np.any(keep) or np.any(phi[keep] <= 0):
            raise ArithmeticError("unresolved certificate weights")
        # p ∝ phi*||J'v_i||; ||J'v_i|| = sigma_i/sigma_creation.
        # alpha ∝ p/sigma_i, cancelling that norm for nonzero projected rows.
        alpha = np.where(keep, phi / norm_creation, 0)
        return alpha / np.sum(alpha)
