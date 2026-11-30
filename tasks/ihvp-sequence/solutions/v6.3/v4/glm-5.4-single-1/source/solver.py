import os
import time
import numpy as np


class Solver:
    def __init__(self, dimension, seed, options):
        self.d = int(dimension)
        self.rng = np.random.default_rng(seed)
        self.options = dict(options or {})
        self.verbose = bool(self.options.get("verbose", os.environ.get("SOLVER_VERBOSE", "0") == "1"))
        self.maxiter = int(self.options.get("maxiter", self.options.get("maxiter_factor", 300)))
        self.maxiter = int(os.environ.get("SOLVER_MAXITER", self.maxiter))
        self.rtol = float(self.options.get("rtol", 1e-9))
        self.warm = bool(self.options.get("warm", os.environ.get("SOLVER_WARM", "1") == "1"))
        self.rank = int(self.options.get("rank", os.environ.get("SOLVER_RANK", 16)))
        self.rank = int(os.environ.get("SOLVER_RANK", self.rank))
        self.lbfgs = bool(self.options.get("lbfgs", os.environ.get("SOLVER_LBFGS", "1") == "1"))
        self.iter_pairs = bool(self.options.get("iter_pairs",
                              os.environ.get("SOLVER_ITER_PAIRS", "0") == "1"))
        self.s_history = []
        self.y_history = []
        self.rho_history = []
        self.x_old = None
        self.total_it = 0
        self.total_hvp = 0
        self.hvp_seconds = 0.0
        self.hvp_calls = 0
        self.deflation_rank = int(self.options.get("deflation_rank",
                                    os.environ.get("SOLVER_DEFLATION", "64")))
        self.ritz = bool(self.options.get("ritz", os.environ.get("SOLVER_RITZ", "1") == "1"))
        self.U = np.empty((self.d, 0), dtype=np.float64)
        self.last_deflated_loss = None
        self.diag_probes = int(self.options.get("diag_probes",
                                  os.environ.get("SOLVER_DIAG", "0")))
        self.diag_shrink = float(self.options.get("diag_shrink",
                                os.environ.get("SOLVER_DIAG_SHRINK", "1")))
        self.inv_diag = None
        self.direct = bool(self.options.get("direct", os.environ.get("SOLVER_DIRECT", "0") == "1"))
        self.reset_phase = bool(self.options.get("reset_phase",
                                 os.environ.get("SOLVER_RESET_PHASE", "0") == "1"))
        self.history_size = int(self.options.get("history_size",
                                  os.environ.get("SOLVER_HISTORY", "0")))
        self.history_ridge = float(self.options.get("history_ridge",
                                     os.environ.get("SOLVER_HISTORY_RIDGE", "1e-8")))
        self.x_history = []

    def _history_start(self, hvp, b, context):
        if not self.x_history:
            return None, None
        X = np.column_stack(self.x_history)
        left, singular, _ = np.linalg.svd(X, full_matrices=False)
        tolerance = max(X.shape) * np.finfo(float).eps * singular[0]
        count = int(np.sum(singular > tolerance))
        Q = left[:, :count]
        HQ = self._hvp(hvp, np.ascontiguousarray(Q))
        G = Q.T @ HQ
        G = 0.5 * (G + G.T)
        eigenvalues, eigenvectors = np.linalg.eigh(G)
        ridge = self.history_ridge * max(float(np.mean(np.diag(G))), 1e-300)
        coefficients = eigenvectors @ (
            (eigenvectors.T @ (Q.T @ b)) / np.maximum(eigenvalues + ridge, 1e-300))
        x = Q @ coefficients
        r = b - HQ @ coefficients
        if self.verbose:
            print("history", context["step"], "rank", count,
                  "xnorm", float(np.linalg.norm(x)), "rnorm", float(np.linalg.norm(r)),
                  flush=True)
        return x, r

    def _remember_pair(self, s, y):
        sy = float(s @ y)
        if not np.isfinite(sy) or sy <= 1e-24 or not np.isfinite(y).all():
            return False
        self.s_history.append(s)
        self.y_history.append(y)
        self.rho_history.append(1.0 / sy)
        excess = len(self.s_history) - self.rank
        if excess > 0:
            del self.s_history[:excess]
            del self.y_history[:excess]
            del self.rho_history[:excess]
        return True

    def _direct_lbfgs(self, hvp, b, context):
        deadline = context["sequence_deadline"]
        if self.x_old is None:
            x = np.zeros_like(b)
            r = b.copy()
        else:
            x = self.x_old.copy()
            r = b - self._hvp(hvp, x)
        bnorm2 = float(b @ b)
        rr = float(r @ r)
        it = 0
        while it < self.maxiter and time.monotonic() < deadline - 0.04:
            if bnorm2 == 0.0 or rr <= self.rtol**2 * bnorm2:
                break
            direction = self._precondition(r)
            dr = float(r @ direction)
            if not np.isfinite(dr) or dr <= 0.0:
                direction = r.copy()
                dr = rr
            hd = self._hvp(hvp, direction)
            curvature = float(direction @ hd)
            if not np.isfinite(curvature) or curvature <= 0.0:
                break
            alpha = dr / curvature
            s = alpha * direction
            y = alpha * hd
            x += s
            r -= y
            self._remember_pair(s, y)
            it += 1
            rr_new = float(r @ r)
            if self.verbose:
                print("lbfgs step", context["step"], "it", it,
                      "rel", (max(rr_new, 0.0) / bnorm2)**0.5, flush=True)
            if not np.isfinite(rr_new):
                break
            rr = rr_new
        return x, it, (max(rr, 0.0) / bnorm2)**0.5

    def _estimate_diagonal(self, hvp, b, context):
        count = self.diag_probes
        R = self.rng.choice(np.array([-1.0, 1.0]), size=(self.d, count))
        HR = self._hvp(hvp, R)
        raw = np.mean(HR * R, axis=1)
        center = float(np.mean(raw))
        estimate = center + self.diag_shrink * (raw - center)
        estimate = np.clip(estimate, float(context["mu"]), float(context["L"]))
        estimate = np.maximum(estimate, np.finfo(float).tiny)
        self.inv_diag = 1.0 / estimate
        if self.verbose:
            print("diagonal", count, "mean", center, "std", float(np.std(raw)),
                  "inv_std", float(np.std(self.inv_diag)), flush=True)

    def _hvp(self, hvp, vector):
        begin = time.monotonic()
        answer = hvp(vector)
        self.hvp_seconds += time.monotonic() - begin
        self.hvp_calls += 1
        self.total_hvp += 1 if vector.ndim == 1 else vector.shape[1]
        return answer

    def _add_basis_vectors(self, vectors, bnorm):
        for vector in vectors:
            v = np.asarray(vector, dtype=np.float64)
            if v.ndim != 1 or not np.isfinite(v).all():
                continue
            vnorm = float(np.linalg.norm(v))
            if vnorm <= 1e-12 * max(bnorm, 1e-300):
                continue
            q = v - self.U @ (self.U.T @ v)
            qnorm = float(np.linalg.norm(q))
            if qnorm <= 1e-7 * vnorm:
                continue
            q /= qnorm
            if self.U.shape[1] >= self.deflation_rank:
                self.U = np.concatenate((self.U[:, 1:], q[:, None]), axis=1)
            else:
                self.U = np.concatenate((self.U, q[:, None]), axis=1)

    def _update_ritz_basis(self, U, HU, directions, products):
        P = np.column_stack(directions)
        HP = np.column_stack(products)
        Q, singular, Vt = np.linalg.svd(P, full_matrices=False)
        tolerance = max(P.shape) * np.finfo(float).eps * singular[0]
        count = int(np.sum(singular > tolerance))
        Q = Q[:, :count]
        HQ = (HP @ Vt[:count].T) / singular[:count]
        if U.shape[1]:
            C = np.concatenate((U, Q), axis=1)
            HC = np.concatenate((HU, HQ), axis=1)
        else:
            C, HC = Q, HQ
        G = C.T @ HC
        G = 0.5 * (G + G.T)
        eigenvalues, eigenvectors = np.linalg.eigh(G)
        count = min(self.deflation_rank, C.shape[1])
        chosen = np.argsort(eigenvalues)[:count]
        self.U = np.ascontiguousarray(C @ eigenvectors[:, chosen])

    def _deflated_cg(self, hvp, b, context):
        deadline = context["sequence_deadline"]
        U = self.U
        k = U.shape[1]
        if self.x_old is not None and self.warm:
            x0 = self.x_old.copy()
            r0 = b - self._hvp(hvp, x0)
        else:
            x0 = np.zeros_like(b)
            r0 = b.copy()
        if k:
            HU = self._hvp(hvp, np.ascontiguousarray(U))
        else:
            HU = np.empty((self.d, 0), dtype=np.float64)
        if k:
            G = U.T @ HU
            G = 0.5 * (G + G.T)
            try:
                c = np.linalg.solve(G, U.T @ r0)
                if not np.isfinite(c).all():
                    raise ValueError("nonfinite projection")
                x0 += U @ c
                r = r0 - HU @ c
            except Exception:
                r = r0.copy()
            # Remove any projection roundoff from the complementary space.
            r -= U @ (U.T @ r)
        else:
            r = r0.copy()
        y = np.zeros_like(b)
        p = r.copy()
        rr = float(r @ r)
        bnorm2 = float(b @ b)
        rz = rr
        it = 0
        directions = []
        alphas = []
        products = []
        while it < self.maxiter and time.monotonic() < deadline - 0.04:
            if rr <= self.rtol**2 * bnorm2 or bnorm2 == 0.0:
                break
            hp = self._hvp(hvp, p)
            raw_hp = hp.copy()
            if k:
                hp -= U @ (U.T @ hp)
            php = float(p @ hp)
            if not np.isfinite(php) or php <= 0.0:
                break
            alpha = rz / php
            y += alpha * p
            r -= alpha * hp
            directions.append(p.copy())
            alphas.append(alpha)
            products.append(raw_hp)
            it += 1
            rr_new = float(r @ r)
            if self.verbose:
                print("def step", context["step"], "rank", k, "it", it,
                      "rel", (max(rr_new, 0.0) / bnorm2)**0.5,
                      "hvp", self.total_hvp, flush=True)
            if not np.isfinite(rr_new):
                break
            beta = rr_new / rr
            p = r + beta * p
            rr = rr_new
            rz = rr
        x = x0 + y
        if not np.isfinite(x).all():
            x = x0.copy()
            y.fill(0.0)
        if it:
            if self.ritz:
                self._update_ritz_basis(U, HU, directions, products)
            elif not self.U.shape[1]:
                self._add_basis_vectors(directions, (bnorm2)**0.5)
            else:
                self._add_basis_vectors([y], (bnorm2)**0.5)
        return x, it, (max(rr, 0.0) / bnorm2)**0.5

    def _precondition(self, r):
        if not self.lbfgs or not self.s_history:
            return r.copy()
        q = r.copy()
        alphas = [0.0] * len(self.s_history)
        for i in range(len(self.s_history) - 1, -1, -1):
            alphas[i] = self.rho_history[i] * float(self.s_history[i] @ q)
            q -= alphas[i] * self.y_history[i]
        y = self.y_history[-1]
        gamma = float(self.s_history[-1] @ y) / max(float(y @ y), 1e-300)
        if not np.isfinite(gamma) or gamma <= 0.0:
            gamma = 1.0
        q *= gamma
        for i, s in enumerate(self.s_history):
            beta = self.rho_history[i] * float(self.y_history[i] @ q)
            q += (alphas[i] - beta) * s
        return q

    def _cg(self, hvp, b, x, context, initial_r=None):
        deadline = context["sequence_deadline"]
        if x is None:
            x = np.zeros_like(b)
            r = b.copy()
        else:
            x = x.copy()
            r = initial_r.copy() if initial_r is not None else b - self._hvp(hvp, x)
        p = r.copy()
        rr = float(r @ r)
        bnorm2 = float(b @ b)
        if self.inv_diag is not None:
            z = r * self.inv_diag
        else:
            z = self._precondition(r)
        p = z
        rz = float(r @ z)
        self._last_r0 = r.copy()
        self._iteration_pairs = []
        it = 0
        if bnorm2 == 0.0 or rr <= self.rtol**2 * bnorm2:
            return x, it, (rr / bnorm2)**0.5
        while it < self.maxiter and time.monotonic() < deadline - 0.04:
            hp = self._hvp(hvp, p)
            php = float(p @ hp)
            if not np.isfinite(php) or php <= 0.0:
                break
            alpha = rz / php
            x += alpha * p
            r -= alpha * hp
            if self.iter_pairs:
                self._iteration_pairs.append((alpha * p.copy(), alpha * hp.copy()))
            it += 1
            if it % 32 == 0:
                r = b - self._hvp(hvp, x)
            if self.inv_diag is not None:
                z = r * self.inv_diag
            else:
                z = self._precondition(r)
            rz_new = float(r @ z)
            rr_new = float(r @ r)
            relative = (max(rr_new, 0.0) / bnorm2)**0.5
            if self.verbose:
                print("step", context["step"], "it", it, "rel", relative,
                      "hvp", self.total_hvp, flush=True)
            if rr_new <= self.rtol**2 * bnorm2 or not np.isfinite(rr_new):
                break
            if rz <= 0.0 or not np.isfinite(rz):
                break
            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new
            rr = rr_new
        self._last_final_r = r.copy()
        return x, it, (max(rr, 0.0) / bnorm2)**0.5

    def solve(self, hvp, b, context):
        start = self.x_old if self.warm else None
        try:
            if self.reset_phase and context.get("phase_changed") and context.get("step", 0) > 0:
                self.s_history.clear()
                self.y_history.clear()
                self.rho_history.clear()
            if self.diag_probes and self.inv_diag is None:
                self._estimate_diagonal(hvp, b, context)
            if self.history_size:
                start, initial_r = self._history_start(hvp, b, context)
            else:
                initial_r = None
            if self.direct:
                x, it, residual = self._direct_lbfgs(hvp, b, context)
            elif self.deflation_rank > 0:
                x, it, residual = self._deflated_cg(hvp, b, context)
            else:
                x, it, residual = self._cg(hvp, b, start, context, initial_r)
        except Exception:
            x = np.zeros_like(b) if start is None else start.copy()
            it, residual = 0, float("inf")
        if (self.deflation_rank <= 0 and start is not None and self.lbfgs
                and not self.direct and not self.iter_pairs and not self.history_size
                and it > 0):
            # r0-r = H(x-x0), since r0 and r are residuals for the same system.
            r0 = self._last_r0
            r = self._last_final_r
            s = x - start
            y = r0 - r
            sy = float(s @ y)
            if np.isfinite(sy) and sy > 1e-24 and np.isfinite(y).all():
                self.s_history.append(s)
                self.y_history.append(y)
                self.rho_history.append(1.0 / sy)
                if len(self.s_history) > self.rank:
                    self.s_history.pop(0)
                    self.y_history.pop(0)
                    self.rho_history.pop(0)
        if self.deflation_rank <= 0 and self.lbfgs and self.iter_pairs:
            for s, y in self._iteration_pairs:
                sy = float(s @ y)
                if np.isfinite(sy) and sy > 0.0:
                    self.s_history.append(s)
                    self.y_history.append(y)
                    self.rho_history.append(1.0 / sy)
                    if len(self.s_history) > self.rank:
                        self.s_history.pop(0)
                        self.y_history.pop(0)
                        self.rho_history.pop(0)
        if not np.isfinite(x).all():
            x = np.zeros_like(b)
        self.x_old = x.copy()
        if self.history_size:
            self.x_history.append(x.copy())
            del self.x_history[:-self.history_size]
        self.total_it += it
        return x, {"iterations": it, "relative_residual": residual,
                   "total_iterations": self.total_it, "total_hvp": self.total_hvp}


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)
