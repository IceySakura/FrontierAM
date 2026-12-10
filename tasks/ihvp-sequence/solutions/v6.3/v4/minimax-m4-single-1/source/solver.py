"""Online SPD sequence solver.

Recycles a rolling window of previous solutions and recent CG search directions
together with their operator images.  The window defines an additive spectral
preconditioner  M^-1 = s^-1 (I-U U^T) + U (U^T H U)^-1 U^T  used inside PCG, and
a Galerkin start.  The residual is always recomputed with the current operator,
so the small drift of the stored images never limits the attainable accuracy.
"""
import sys
import time
import numpy as np

N_SOL = 12            # previous solutions kept in the window
N_DIR = 44            # recent search directions kept in the window
SAFETY = 4.5          # seconds kept below the sequence deadline
OVERHEAD = 0.0010     # estimated non-HVP cost of one PCG iteration (s)
SOL_KEEP = 16


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Solver:
    D = None
    HD = None

    def __init__(self, d, seed, options):
        self.d = d
        self.rng = np.random.default_rng(seed)
        self.nsol = N_SOL
        self.ndir = N_DIR
        self.U = np.zeros((d, 0))
        self.W = np.zeros((d, 0))
        self.C = np.zeros((0, 0))
        self.Ginv = np.zeros((0, 0))
        self.inv_sigma = 1.0
        self.k = 0
        self.xprev = None
        self.sol_x = np.zeros((d, SOL_KEEP))
        self.sol_hx = np.zeros((d, SOL_KEEP))
        self.nsol_kept = 0
        self.hvp_time = 0.0
        self.hvp_count = 0
        self.mu = 1.0
        self.L = 1.0

    def _hvp(self, hvp, v):
        t = time.perf_counter()
        out = hvp(v)
        self.hvp_time += time.perf_counter() - t
        self.hvp_count += 1
        return out

    def _apply(self, r):
        if self.k == 0:
            return r * self.inv_sigma
        return r * self.inv_sigma + self.U @ (self.C @ (self.U.T @ r))

    def _build(self):
        """Orthonormalise the recycled window and build the preconditioner."""
        d = self.d
        parts_z = []
        parts_h = []
        ns = min(self.nsol_kept, self.nsol)
        if ns > 0:
            parts_z.append(self.sol_x[:, :ns])
            parts_h.append(self.sol_hx[:, :ns])
        if self.D is not None and self.D.shape[1] > 0:
            parts_z.append(self.D)
            parts_h.append(self.HD)
        if not parts_z:
            self.k = 0
            self.U = np.zeros((d, 0))
            self.W = np.zeros((d, 0))
            self.C = np.zeros((0, 0))
            self.Ginv = np.zeros((0, 0))
            return
        Z = np.concatenate(parts_z, axis=1)
        HZ = np.concatenate(parts_h, axis=1)
        B = Z.T @ Z
        B = 0.5 * (B + B.T)
        ev, V = np.linalg.eigh(B)
        keep = ev > 1e-9 * max(ev.max(), 1e-300)
        if not keep.any():
            self.k = 0
            return
        T = V[:, keep] / np.sqrt(ev[keep])
        U = Z @ T
        W = HZ @ T
        G = U.T @ W
        G = 0.5 * (G + G.T)
        ge, gv = np.linalg.eigh(G)
        ge = np.maximum(ge, 1e-10 * max(ge.max(), 1e-300))
        Ginv = (gv / ge) @ gv.T
        lo = float(ge.min())
        hi = float(ge.max())
        sigma = float(np.sqrt(max(lo, self.mu) * min(hi, self.L)))
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = float(np.sqrt(self.mu * self.L))
        self.inv_sigma = 1.0 / sigma
        self.C = Ginv - self.inv_sigma * np.eye(U.shape[1])
        self.Ginv = Ginv
        self.U = U
        self.W = W
        self.k = U.shape[1]

    def solve(self, hvp, b, context):
        d = self.d
        t0 = time.perf_counter()
        self.mu = float(context.get('mu', 1.0))
        self.L = float(context.get('L', 1.0))
        if self.hvp_count == 0:
            self.inv_sigma = 1.0 / float(np.sqrt(self.mu * self.L))
        steps_left = max(1, int(context['steps']) - int(context['step']))
        target = float(context['deadline']) - SAFETY
        budget = max(0.03, (target - t0) / steps_left)
        hcost = self.hvp_time / self.hvp_count if self.hvp_count >= 4 else 0.004
        m = int(max(2, (budget - 0.02) / (hcost + OVERHEAD)))
        m = min(m, 220)

        self._build()

        # ---- warm start + Galerkin correction over the recycled window
        if self.xprev is not None:
            x = self.xprev.copy()
        else:
            x = np.zeros(d)
        r = b - self._hvp(hvp, x)
        if self.k > 0:
            c = self.Ginv @ (self.U.T @ r)
            x = x + self.U @ c
            r = b - self._hvp(hvp, x)
        nb = float(np.linalg.norm(b)) + 1e-300

        # ---- PCG
        D = np.zeros((d, m))
        HD = np.zeros((d, m))
        z = self._apply(r)
        p = z.copy()
        rz = float(r @ z)
        it = 0
        hard_stop = target + 1.5
        for i in range(m):
            if time.perf_counter() > hard_stop:
                break
            Ap = self._hvp(hvp, p)
            D[:, i] = p
            HD[:, i] = Ap
            pAp = float(p @ Ap)
            if not np.isfinite(pAp) or pAp <= 0:
                break
            alpha = rz / pAp
            x += alpha * p
            r -= alpha * Ap
            it = i + 1
            if i + 1 >= m:
                break
            z = self._apply(r)
            rz_new = float(r @ z)
            if not np.isfinite(rz_new) or rz <= 0:
                break
            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new
        relres = float(np.linalg.norm(r)) / nb
        self.xprev = x

        # ---- roll the window
        nd = min(self.ndir, it)
        self.D = D[:, it - nd:it].copy() if nd > 0 else None
        self.HD = HD[:, it - nd:it].copy() if nd > 0 else None
        if self.nsol_kept < SOL_KEEP:
            self.sol_x[:, self.nsol_kept] = x
            self.sol_hx[:, self.nsol_kept] = b - r
            self.nsol_kept += 1
        else:
            self.sol_x[:, :-1] = self.sol_x[:, 1:]
            self.sol_hx[:, :-1] = self.sol_hx[:, 1:]
            self.sol_x[:, -1] = x
            self.sol_hx[:, -1] = b - r

        dt = time.perf_counter() - t0
        log(f"step {context['step']:2d} it {it:3d} k {self.k:3d} relres {relres:.3e} "
            f"sig {1.0/self.inv_sigma:.3g} t {dt:.3f} hvp {self.hvp_count}")
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)
