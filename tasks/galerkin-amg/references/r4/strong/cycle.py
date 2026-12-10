"""Strict work accounting and matrix-only tuning of the linear AMG cycle."""
from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

from reduction import canonical


@dataclass(frozen=True)
class Plan:
    ordering: str
    omega: float
    scale: float
    nu: tuple[int, ...]
    gamma: tuple[int, ...]


def work(levels, transfers, nu, gamma):
    total = levels[-1].shape[0] ** 2
    for A, P, v, g in reversed(list(zip(levels, transfers, nu, gamma))):
        total = (2 * v + 1) * A.nnz + 2 * P.nnz + g * total
    return total


def schedules(levels, transfers, budget, brief):
    count = len(transfers)
    if not count:
        return [((), ())]
    allowed = int(budget * levels[0].nnz)
    result = {}

    def place(nu, gamma, steps):
        if work(levels, transfers, nu, gamma) > allowed:
            return
        indices = {"v": nu, "g": gamma}
        for kind, j in steps:
            chosen = indices[kind]
            chosen[j] += 1
            if work(levels, transfers, nu, gamma) > allowed:
                chosen[j] -= 1
        result.setdefault((tuple(nu), tuple(gamma)), None)

    g = [("g", j) for j in range(count - 1)]
    v = [("v", j) for _ in range(4) for j in range(count)]
    for steps in (g + v, [("v", 0)] + g + v, [("v", 0)] * 3 + g + v):
        place([1] * count, [1] * count, steps)
    if not brief:
        v = [("v", j) for _ in range(4) for j in range(1, count)]
        g = g[1:]
        for nu0, gamma0 in product(range(1, 6), range(1, min(3, count) + 1)):
            for steps in (g + v, v + g):
                place([nu0] + [1] * (count - 1), [gamma0] + [1] * (count - 1), steps)
    return list(result)


class Probe:
    """Setup-only applications; the grader rebuilds its own cycle from the output."""

    def __init__(self, levels, transfers, roots, budget):
        self.levels = levels
        self.transfers = transfers
        self.budget = budget
        self.base = [csgraph.reverse_cuthill_mckee(A, symmetric_mode=True) for A in levels[:-1]]
        self.C = []
        for A, c in zip(levels, roots):
            mask = np.zeros(A.shape[0], dtype=bool)
            mask[c] = True
            self.C.append(mask)
        gram = levels[-1].toarray()
        self.exact = la.cho_solve(la.cho_factor(gram), np.eye(gram.shape[0]))
        self.geometry = {}
        self.solves = {}
        self.diagonal_scale = 1.0 / np.sqrt(levels[0].diagonal())

    def order(self, kind):
        if kind == "rcm":
            return self.base
        if kind == "rcm_reverse":
            return [p[::-1] for p in self.base]
        if kind == "cf":
            return [np.r_[p[c[p]], p[~c[p]]] for p, c in zip(self.base, self.C)]
        if kind == "fc":
            return [np.r_[p[~c[p]], p[c[p]]] for p, c in zip(self.base, self.C)]
        raise ValueError(f"unknown SSOR order {kind}")

    def operators(self, plan):
        key = (plan.ordering, plan.omega)
        if plan.ordering not in self.geometry:
            data = []
            for A, P, p in zip(self.levels, self.transfers, self.order(plan.ordering)):
                Ao = canonical(A[p, :][:, p])
                Po = canonical(P[p, :])
                data.append((Ao, Po, canonical(Po.T), p, sp.tril(Ao, k=-1, format="csc")))
            self.geometry[plan.ordering] = data
        if key not in self.solves:
            for lv, (Ao, P, PT, p, lower) in enumerate(self.geometry[plan.ordering]):
                factor_key = (plan.ordering, plan.omega if lv == 0 else 1.13, lv)
                if factor_key not in self.solves:
                    L = lower + sp.diags(Ao.diagonal() / factor_key[1], format="csc")
                    self.solves[factor_key] = spla.splu(L, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                                                        options={"Equil": False})
            self.solves[key] = [
                (Ao, P, PT, p, self.solves[plan.ordering, plan.omega if lv == 0 else 1.13, lv])
                for lv, (Ao, P, PT, p, _) in enumerate(self.geometry[plan.ordering])
            ]
        return self.solves[key]

    def apply(self, b, operators, plan, lv=0):
        if lv == len(operators):
            return self.exact @ b
        A, P, PT, p, lu = operators[lv]
        rhs = b[p]
        x = lu.solve(rhs)
        for _ in range(plan.nu[lv] - 1):
            x += lu.solve(rhs - A @ x)
        r = PT @ (rhs - A @ x)
        scale = plan.scale if lv == 0 else 1.0
        ec = scale * self.apply(r, operators, plan, lv + 1)
        for _ in range(1, plan.gamma[lv]):
            ec += scale * self.apply(r - self.levels[lv + 1] @ ec, operators, plan, lv + 1)
        x += P @ ec
        for _ in range(plan.nu[lv]):
            x += lu.solve(rhs - A @ x, "T")
        out = np.empty_like(x)
        out[p] = x
        return out

    def condition(self, plan, steps, seed=48331, deadline=np.inf):
        """Approximate kappa by a small, fully reorthogonalized Ritz problem."""
        A = self.levels[0]
        ops = self.operators(plan)
        n = A.shape[0]
        steps = min(n, steps)
        v = np.random.default_rng(seed).standard_normal(n) * self.diagonal_scale
        w = A @ v
        V = np.empty((n, steps), order="F")
        AV = np.empty_like(V, order="F")
        rayleigh = np.empty(steps)
        coupling = np.empty(steps - 1)
        for j in range(steps):
            if j % 4 == 0 and time.monotonic() >= deadline:
                raise TimeoutError("cycle probe time exhausted")
            norm_sq = float(np.dot(v, w))
            if not np.isfinite(norm_sq):
                return np.inf
            if norm_sq <= 1e-30:
                rayleigh, coupling = rayleigh[:j], coupling[:j - 1]
                break
            scale = np.sqrt(norm_sq)
            v /= scale
            w /= scale
            V[:, j], AV[:, j] = v, w
            z = self.apply(w, ops, plan)
            rayleigh[j] = np.dot(w, z)
            for _ in range(2):
                z -= V[:, :j + 1] @ (AV[:, :j + 1].T @ z)
            if j + 1 < steps:
                v, w = z, A @ z
                coupling[j] = np.sqrt(max(np.dot(v, w), 0.0))
        if rayleigh.size == 0 or not np.all(np.isfinite(rayleigh)) or not np.all(np.isfinite(coupling)):
            return np.inf
        ev = la.eigvalsh_tridiagonal(rayleigh, coupling)
        return ev[-1] / ev[0] if ev[0] > 0 else np.inf

    def screen(self, deadline):
        choices = schedules(self.levels, self.transfers, self.budget, brief=True)
        if not choices:
            raise ValueError("no legal cycle")
        best, value = None, np.inf
        # Compare work allocations at a fixed damping; one C/F-ordered probe
        # helps reject a hierarchy only when both orderings are poor.
        for nu, gamma in choices:
            plan = Plan("rcm", 1.30, 1.12, nu, gamma)
            try:
                x = self.condition(plan, 14, deadline=deadline)
            except TimeoutError:
                break
            if x < value:
                best, value = plan, x
        if best is not None:
            alt = Plan("cf", 1.12, 1.12, best.nu, best.gamma)
            try:
                x = self.condition(alt, 14, deadline=deadline)
            except TimeoutError:
                return value, best
            if x < value:
                best, value = alt, x
        if best is None:
            raise ValueError("no stable cycle estimate")
        return value, best

    def refine(self, first, deadline):
        n_iter = 16
        tested = {}

        def test(plan):
            if plan not in tested and time.monotonic() < deadline:
                try:
                    tested[plan] = self.condition(plan, n_iter, deadline=deadline)
                except TimeoutError:
                    pass

        test(first)
        for nu, gamma in schedules(self.levels, self.transfers, self.budget, brief=False):
            test(Plan(first.ordering, first.omega, 1.12, nu, gamma))
        if not tested:
            return (np.inf, first)
        p = min(tested, key=tested.get)
        for kind, omega in (
            ("rcm", 1.16), ("rcm", 1.40), ("rcm", 1.55),
            ("cf", 1.05), ("cf", 1.24), ("cf", 1.44), ("fc", 1.15),
        ):
            test(Plan(kind, omega, p.scale, p.nu, p.gamma))
        best_two = sorted(tested, key=tested.get)[:2]
        for p in best_two:
            for eta in (1.0, 1.20, 1.32, 1.44):
                test(Plan(p.ordering, p.omega, eta, p.nu, p.gamma))
        ranked = sorted(tested, key=tested.get)
        finalists = []
        for p in ranked[:2]:
            try:
                finalists.append((self.condition(p, 32, deadline=deadline), p))
            except TimeoutError:
                break
        if not finalists:
            return tested[ranked[0]], ranked[0]
        return min(finalists, key=lambda x: x[0])


def metadata(plan):
    levels = [
        {"smoother": "ssor", "omega": plan.omega if lv == 0 else 1.13,
         "nu": nu, "gamma": gamma}
        for lv, (nu, gamma) in enumerate(zip(plan.nu, plan.gamma))
    ]
    if levels and plan.scale != 1.0:
        levels[0]["poly"] = [
            (-1) ** (j - 1) * comb(plan.gamma[0], j) * plan.scale ** j
            for j in range(1, plan.gamma[0] + 1)
        ]
    return levels
