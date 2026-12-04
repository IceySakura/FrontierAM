#!/usr/bin/env python3
"""Setup for a work-constrained variational multigrid cycle."""
from __future__ import annotations

import time

START = time.monotonic()

import ctypes as ct
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import scipy.sparse.linalg as sla


IP = ct.POINTER(ct.c_int32)
DP = ct.POINTER(ct.c_double)
INT = ct.c_int32


def ip(x):
    return x.ctypes.data_as(IP) if x is not None else None


def dp(x):
    return x.ctypes.data_as(DP) if x is not None else None


class CSR(ct.Structure):
    _fields_ = [("ptr", IP), ("idx", IP), ("val", DP)]

    @staticmethod
    def from_matrix(x):
        return CSR(ip(x.indptr), ip(x.indices), dp(x.data))


class LevelSpec(ct.Structure):
    _fields_ = [("a", CSR), ("p", CSR), ("t", CSR), ("perm", IP),
                ("dinv", DP), ("weights", DP), ("n", INT), ("nc", INT),
                ("kind", INT), ("nu", INT), ("gamma", INT)]


LIB = ct.CDLL(str(Path(__file__).with_name("kernels.so")))
LIB.select_cf.argtypes = [INT, CSR, DP, DP, ct.c_double, INT, INT, IP]
LIB.select_cf.restype = INT
LIB.peel_order.argtypes = [INT, CSR, DP, IP, INT, IP]
LIB.peel_order.restype = None
LIB.heaviest_roots.argtypes = [INT, CSR, DP, INT, IP, IP]
LIB.heaviest_roots.restype = INT
LIB.select_facilities.argtypes = [INT, CSR, DP, ct.c_double, INT, INT, INT, DP, IP]
LIB.select_facilities.restype = INT
LIB.select_rs.argtypes = [INT, CSR, DP, DP, ct.c_double, INT, INT, IP]
LIB.select_rs.restype = INT
LIB.select_clusters.argtypes = [INT, CSR, DP, DP, ct.c_double, INT, INT, IP, IP]
LIB.select_clusters.restype = INT
LIB.select_lines.argtypes = [INT, CSR, CSR, ct.c_double, ct.c_double, INT, INT,
                            IP, IP, DP]
LIB.select_lines.restype = INT
LIB.harmonic_pattern.argtypes = [INT, INT, CSR, IP, INT, INT, INT, IP, DP]
LIB.harmonic_pattern.restype = None
LIB.symbolic_budget.argtypes = [INT, INT, CSR, DP, INT, ct.c_double, ct.c_double, IP, DP]
LIB.symbolic_budget.restype = None
LIB.mass_rows.argtypes = [INT, CSR, IP, DP, DP, INT, ct.c_double, IP, DP]
LIB.mass_rows.restype = None
LIB.refine_pattern.argtypes = [INT, CSR, DP, IP, IP, IP, DP, INT, DP]
LIB.refine_pattern.restype = None
LIB.apply_cycle.argtypes = [ct.POINTER(LevelSpec), INT, DP, DP, DP, DP]
LIB.apply_cycle.restype = None
LIB.smooth_error.argtypes = [ct.POINTER(LevelSpec), DP, DP, INT]
LIB.smooth_error.restype = None


def canon(a):
    a = a.tocsr()
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    a.indptr = np.ascontiguousarray(a.indptr, dtype=np.int32)
    a.indices = np.ascontiguousarray(a.indices, dtype=np.int32)
    a.data = np.ascontiguousarray(a.data, dtype=np.float64)
    return a


@dataclass
class Matrix:
    a: sp.csr_matrix

    def __post_init__(self):
        self.n = self.a.shape[0]
        self.d = self.a.diagonal()
        self.m = self.a.nnz
        if np.any(self.d <= 0.) or not np.all(np.isfinite(self.a.data)):
            raise ValueError("invalid Galerkin diagonal")
        self.native = CSR.from_matrix(self.a)
        self.rows = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(self.a.indptr))
        self.ad = np.asarray(abs(self.a).sum(axis=1)).ravel()
        self.sums = np.asarray(self.a.sum(axis=1)).ravel()
        self.pin = np.clip(self.sums / self.d, 0., 1.)
        self._weights = {}
        self._modes = {}
        self._priorities = {}
        self._islands = False

    def islands(self):
        if self._islands is False:
            self._islands = None
            take = self.a.data < 0.
            w = np.sort(-self.a.data[take])
            l, r = w.size//2, min(w.size-1, int(.997*w.size))
            if r <= l:
                return None
            logw = np.log(w)
            gap = logw[l+1:r+1] - logw[l:r]
            k = int(np.argmax(gap))
            if gap[k] >= math.log(40.):
                cut = math.exp(.5*(logw[l+k] + logw[l+k+1]))
                strong = self.a.copy()
                strong.data = (strong.data < -cut).astype(np.float64)
                strong.eliminate_zeros()
                _, ids = csg.connected_components(strong, directed=False)
                counts = np.bincount(ids)
                self._islands = np.where(counts[ids] > 1, ids, -1)
        return self._islands

    def weights(self, kind):
        if kind not in self._weights:
            if kind.startswith("island:"):
                a = self.weights(kind.split(":", 1)[1]).copy()
                ids = self.islands()
                if ids is not None:
                    rows = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(a.indptr))
                    a.data[(ids[rows] >= 0) & (ids[a.indices] != ids[rows])] = 0.
                self._weights[kind] = canon(a)
                return self._weights[kind]
            a = self.a.copy()
            a.data = np.maximum(0., -a.data) + .05 * np.maximum(0., a.data)
            a.data[self.rows == a.indices] = 0.
            a.eliminate_zeros()
            rows = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(a.indptr))
            mass = np.asarray(a.sum(axis=1)).ravel()
            if kind == "walk":
                denom = np.maximum(self.d, mass)
                a.data /= denom[rows]
            else:
                mx = np.zeros(self.n)
                np.maximum.at(mx, rows, a.data)
                m1 = np.maximum(mx[rows], 1e-90)
                m2 = np.maximum(mx[a.indices], 1e-90)
                if kind == "aff_bal":
                    a.data /= np.sqrt(m1*m2)
                elif kind == "aff_dir":
                    a.data /= m1
                elif kind == "aff_sym":
                    a.data /= np.sqrt(self.d[rows]*self.d[a.indices])
                    a.data = np.minimum(2.0*a.data, 1.)
                elif kind == "aff_min":
                    a.data /= np.minimum(m1,m2)
                elif kind in ("algebraic", "aligned"):
                    # Joint edge strength from conductivity and smooth-vector distance.
                    t = np.random.default_rng(8175).standard_normal((self.n, 12))
                    for _ in range(9):
                        t -= .91 * (self.a @ t) / self.ad[:, None]
                    delta = t[rows] - t[a.indices]
                    dr = np.einsum("ij,ij->i", delta, delta)
                    den = np.einsum("ij,ij->i", t, t)
                    dr /= np.sqrt(den[rows]*den[a.indices]) + 1e-20
                    a.data /= np.sqrt(m1*m2)
                    if kind == "algebraic":
                        a.data = np.sqrt(a.data) / (1.+1.25*dr)
                    else:
                        a.data /= 1.+.8*dr
                a.data *= .79
            self._weights[kind] = canon(a)
        return self._weights[kind]

    def mode(self, kind):
        if kind not in self._modes:
            v = np.ones(self.n)
            if kind != "one" and (self.pin.max() > .004 or self.sums.min() < -1e-10*self.d.max()):
                for _ in range(15 if kind == "relax" else 5):
                    v -= .90 * (self.a @ v) / self.ad
                v = np.clip(v, .008, 5.)
            self._modes[kind] = v
        return self._modes[kind]

    def priority(self, kind):
        if kind not in self._priorities:
            if kind == 0:
                pr = np.ones(self.n)
            else:
                deg = np.maximum(1, np.diff(self.a.indptr)-1)
                if kind == 1:
                    pr = np.clip((deg / np.median(deg))**.30, .8, 1.8)
                elif kind == 2:
                    pr = np.clip((self.d / np.median(self.d))**.10, .52, 1.7)
                else:
                    pr = np.clip((self.d / np.median(self.d))**(-.10), .60, 1.65)
            self._priorities[kind] = np.ascontiguousarray(pr)
        return self._priorities[kind]


@dataclass(frozen=True)
class Config:
    method: str = "facility"
    ratio: float = .20
    cap: int = 2
    theta: float = .72
    seed: int = 1
    rule: int = 0
    rad: int = 3
    strength: str = "aff_bal"
    steps: int = 11
    refine: int = 12
    mode: str = "relax"
    tail: int = 158
    ordering: int = 0
    omega: float = 1.
    tune: int = 0
    drop: float = 0.
    priority: int = 0
    mass: float = 0.
    fill: float = 0.
    island: bool = False


def choose_cf(m, c):
    cf = np.empty(m.n, dtype=np.int32)
    labels = None
    if c.method == "reserve":
        nc = LIB.select_cf(m.n, m.native, dp(m.d), dp(m.pin),
                           c.theta, c.rule, c.seed, ip(cf))
    else:
        key = "island:" + c.strength if c.island else c.strength
        q = CSR.from_matrix(m.weights(key))
        if c.method == "rs":
            nc = LIB.select_rs(m.n, q, dp(m.d), dp(m.pin), c.theta, c.rule, c.seed, ip(cf))
        elif c.method == "line":
            lc = np.empty((m.n, 2), dtype=np.int32)
            lv = np.empty((m.n, 2), dtype=np.float64)
            nc = LIB.select_lines(m.n, q, m.native, c.ratio, c.theta, c.rule, c.seed,
                                  ip(cf), ip(lc), dp(lv))
            labels = (lc, lv)
        elif c.method == "clusters":
            labels = np.empty(m.n, dtype=np.int32)
            nc = LIB.select_clusters(m.n, q, dp(m.pin), dp(m.priority(c.priority)),
                                     c.ratio, c.rule, c.seed, ip(cf), ip(labels))
        else:
            nc = LIB.select_facilities(m.n, q, dp(m.pin), c.ratio, c.rad,
                                      c.rule, c.seed, dp(m.priority(c.priority)), ip(cf))
    if c.island and labels is None:
        ids = m.islands()
        if ids is not None:
            has = set(ids[cf >= 0])
            for ii in np.argsort(-m.d, kind="stable"):
                cid = ids[ii]
                if cid >= 0 and cid not in has:
                    cf[ii] = nc
                    nc += 1
                    has.add(cid)
    return cf, nc, labels


def interpolate(m, cf, nc, c, labels=None):
    if c.mass > 0.:
        p = mass_interpolate(m, cf, nc, c)
        if p is not None:
            return p, cf
    q = CSR.from_matrix(m.weights("island:walk" if c.island else "walk"))
    cols = np.empty((m.n, c.cap), dtype=np.int32)
    vals = np.empty((m.n, c.cap), dtype=np.float64)
    LIB.harmonic_pattern(m.n, nc, q, ip(cf), c.cap, max(8, 2*c.cap),
                         c.steps, ip(cols), dp(vals))
    if c.method == "line" and labels is not None:
        lc, lv = labels
        if c.cap == 2 and c.rule != 1:
            # Preserve both path endpoints when the line is well defined.
            use = (lc[:, 1] >= 0) & (lv.min(axis=1) > .02)
            cols[use] = lc[use]
            vals[use] = lv[use]
        else:
            for j in (0, 1):
                use = np.flatnonzero((lc[:, j] >= 0) & (lv[:, j] > .09) &
                                     ~np.any(cols == lc[:, j, None], axis=1))
                use = use[vals[use, -1] < .65*vals[use, 0]]
                cols[use, -1] = lc[use, j]
                vals[use, -1] = np.maximum(.25*lv[use, j]*vals[use, 0], 1e-14)
    elif labels is not None:
        if c.cap == 1:
            cols[:, 0] = labels
            vals[:, 0] = 1.
        else:
            useful = (cf < 0) & ~np.any(cols == labels[:, None], axis=1)
            use = np.flatnonzero(useful & (vals[:, -1] < .25 * vals[:, 0]))
            places = np.minimum(c.cap-1, np.sum(cols[use] >= 0, axis=1))
            cols[use, places] = labels[use]
            vals[use, places] = np.maximum(.13 * vals[use, 0], 1e-14)
    return supported_pattern(m, cf, nc, c, cols, vals)


def supported_pattern(m, cf, nc, c, cols, vals):
    if c.drop > 0 and c.cap > 1:
        mask = vals[:, 1:] < c.drop * vals[:, :1]
        cols[:, 1:][mask] = -1
        vals[:, 1:][mask] = 0.
    if c.fill > 0. and c.cap > 1:
        LIB.symbolic_budget(m.n, nc, m.native, dp(m.d), c.cap, c.fill,
                            .12, ip(cols), dp(vals))
    # Promote unrepresented vertices rather than give a near-null mode a hole.
    absent = np.flatnonzero(cols[:, 0] < 0)
    if absent.size:
        if nc + absent.size >= m.n:
            return None, cf
        cf[absent] = np.arange(nc, nc + absent.size)
        cols[absent, 0] = cf[absent]
        vals[absent, 0] = 1.
        nc += absent.size
    cset = np.flatnonzero(cf >= 0)
    cset = cset[np.argsort(cf[cset])]
    v = m.mode(c.mode)
    vc = np.ascontiguousarray(v[cset])
    mask = cols >= 0
    # Reproduction of a single positive relaxed prototype is kept during PCG.
    y = np.where(mask, vc[np.maximum(cols, 0)], 0.)
    val_target = np.einsum("ij,ij->i", y, vals)
    vals *= (v / np.maximum(1e-90, val_target))[:, None]
    # A nearly unused anchor can still be useful for local affinity elsewhere;
    # zeros are removed only after the interpolation has been fitted.
    count = np.sum(mask, axis=1, dtype=np.int32)
    ptr = np.empty(m.n + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(count, out=ptr[1:])
    p = sp.csr_matrix((vals[mask], cols[mask], ptr), shape=(m.n, nc))
    p.sort_indices()
    if c.cap > 1 and c.refine > 0:
        LIB.refine_pattern(m.n, m.native, dp(m.d), ip(cf), ip(p.indptr),
                           ip(p.indices), dp(vc), c.refine, dp(p.data))
        # Remove only interpolation coefficients indistinguishable from zero.
        p.data[np.abs(p.data) < 2e-15] = 0.
    return canon(p), cf


def mass_interpolate(m, cf, nc, c):
    """Truncated direct harmonic rows, including an implicit ground option."""
    if np.any(m.a.data[m.rows != m.a.indices] > 0.):
        return None
    if np.min(m.sums / m.d) < -1e-8:
        return None
    cols = np.full((m.n, c.cap), -1, dtype=np.int32)
    vals = np.zeros((m.n, c.cap), dtype=np.float64)
    LIB.mass_rows(m.n, m.native, ip(cf), dp(m.d), dp(m.sums),
                  c.cap, c.mass, ip(cols), dp(vals))
    drops = np.sum((cf < 0) & (cols[:, 0] == -2))
    if drops:
        return None
    stored = cols >= 0
    ptr = np.empty(m.n+1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(np.sum(stored, axis=1, dtype=np.int32), out=ptr[1:])
    return canon(sp.csr_matrix((vals[stored], cols[stored], ptr), shape=(m.n, nc)))


def galerkin(m, p):
    t = canon(p.T)
    raw = t @ m.a @ p
    return Matrix(canon(.5 * (raw + raw.T))), t


def root_transfer(m, degree_cap=31):
    # Tiny signed roundoff in a Galerkin row sum does not create an edge.
    if np.any(m.a.data[m.rows != m.a.indices] > 0.):
        return None
    cf = np.empty(m.n, dtype=np.int32)
    lab = np.empty(m.n, dtype=np.int32)
    nc = LIB.heaviest_roots(m.n, m.native, dp(m.sums), degree_cap, ip(cf), ip(lab))
    if not 0 < nc < m.n:
        return None
    keep = np.flatnonzero(lab >= 0)
    p = canon(sp.csr_matrix((np.ones(keep.size), (keep, lab[keep])), shape=(m.n, nc)))
    new, pt = galerkin(m, p)
    return Transfer(m, p, pt, new, cf_order(m, cf, 0), cf)


def root_hierarchy(m, nmax, fold=1, cap=31):
    levels = []
    while m.n > nmax:
        first = root_transfer(m, cap)
        if first is None:
            return None
        t = first
        p = first.p
        cset = np.flatnonzero(first.cf >= 0)
        for _ in range(fold-1):
            if t.new.n <= nmax:
                break
            t2 = root_transfer(t.new, cap)
            if t2 is None:
                break
            p = canon(p @ t2.p)
            cset = cset[t2.cf >= 0]
            t = t2
        if t is not first:
            cf = np.full(m.n,-1, dtype=np.int32)
            cf[cset] = np.arange(cset.size)
            new, pt = galerkin(m, p)
            t = Transfer(m, p, pt, new, cf_order(m, cf, 0), cf)
        levels.append(t)
        m = t.new
    return levels


def root_choices(m, nmax, limit):
    """Construct full hierarchies before making a choice under the hard budget."""
    for fold, cap in ((1,31),(2,31),(3,64),(4,128),(6,m.n)):
        levels = root_hierarchy(m, nmax, fold, cap)
        if levels and count_work(levels, (Sweep(),)*len(levels)) <= limit:
            yield levels


def cf_order(m, cf, ordering):
    if ordering >= 8:
        perm = np.empty(m.n, dtype=np.int32)
        LIB.peel_order(m.n, m.native, dp(m.d), ip(cf), ordering-8, ip(perm))
        return perm
    cs = np.flatnonzero(cf >= 0)
    fs = np.flatnonzero(cf < 0)
    if ordering in (2, 3):
        cs = cs[np.argsort(m.d[cs], kind="stable")]
        fs = fs[np.argsort(m.d[fs], kind="stable")]
    if ordering in (4, 5):
        order = csg.reverse_cuthill_mckee(m.a, symmetric_mode=True)
        cs, fs = order[cf[order] >= 0], order[cf[order] < 0]
    if ordering in (6, 7):
        cs = cs[np.argsort(m.d[cs], kind="stable")][::-1]
        fs = fs[np.argsort(m.d[fs], kind="stable")][::-1]
    return np.ascontiguousarray(np.r_[fs, cs] if ordering % 2 else np.r_[cs, fs],
                                dtype=np.int32)


@dataclass
class Transfer:
    m: Matrix
    p: sp.csr_matrix
    t: sp.csr_matrix
    new: Matrix
    perm: np.ndarray
    cf: np.ndarray | None = None
    spectral: bool = False


def extension(m, conf, room, nmax, deep=False):
    """Admit a transfer using its exact fill, trying smaller local supports."""
    if deep:
        conf = replace(conf, ratio=min(conf.ratio, .21), mode="relax",
                       method=("facility" if conf.method in ("rs", "line") else conf.method))
    conf = replace(conf, cap=min(conf.cap, max(1, m.n - 1)))
    alternatives = [conf]
    if conf.method in ("reserve", "rs", "line"):
        alternatives += [
            replace(conf, method="facility", ratio=.20,
                    cap=min(conf.cap, 2), rule=1),
            replace(conf, method="facility", ratio=.11, cap=min(conf.cap, 2), rule=1),
        ]
    else:
        alternatives += [
            replace(conf, ratio=.74*conf.ratio, rad=max(conf.rad, 3)),
            replace(conf, ratio=.54*conf.ratio, rad=max(conf.rad, 3), cap=min(conf.cap, 2)),
        ]
    alternatives += [replace(conf, method="facility", ratio=r, cap=1, rule=1) for r in (.16, .09)]
    for c in alternatives:
        cf, nc, labels = choose_cf(m, c)
        if nc >= m.n or nc > min(3000, .80*m.n) or nc < 1:
            continue
        p, cf = interpolate(m, cf, nc, c, labels)
        if p is None or p.shape[1] > .88*m.n:
            continue
        local = 3*m.m + 2*p.nnz
        if local + 1 > room:
            continue
        new, t = galerkin(m, p)
        if new.n <= nmax:
            lower = new.n**2
        else:
            lower = 3*new.m + 2*min(nmax, new.n) + 1
        if local + lower <= room:
            return Transfer(m, p, t, new, cf_order(m, cf, c.ordering), cf)
    return None


def tail_basis(m, room, nmax, omega):
    """Small dense tail: select the slow left singular vectors of a GS sweep."""
    n = m.n
    k = min(n - 1, nmax)
    while k > 0 and 3*m.m + 2*n*k + k*k > room:
        k -= 1
    if k < min(8, nmax):
        return None
    pord = csg.reverse_cuthill_mckee(m.a, symmetric_mode=True)
    a = m.a[pord, :][:, pord].toarray()
    l = la.cholesky(a, lower=True, check_finite=False)
    s = np.tril(a)
    s.flat[::n+1] /= omega
    e = np.eye(n) - l.T @ la.solve_triangular(s, l, lower=True, check_finite=False)
    q = e @ e.T
    _, u = la.eigh(q, subset_by_index=(n-k, n-1), driver="evr", check_finite=False)
    p0 = la.solve_triangular(l.T, u, check_finite=False)
    p0 /= np.max(np.abs(p0), axis=0, keepdims=True)
    p = np.empty_like(p0)
    p[pord] = p0
    p = canon(sp.csr_matrix(p))
    new, t = galerkin(m, p)
    return Transfer(m, p, t, new, np.ascontiguousarray(pord, dtype=np.int32),
                    spectral=True)


def last_resort(m, nmax):
    # Piecewise constants on algebraic clusters, used only to ensure feasibility.
    k = min(m.n - 1, nmax)
    a = m.a
    order = csg.reverse_cuthill_mckee(a, symmetric_mode=True)
    ids = np.empty(m.n, dtype=np.int32)
    ids[order] = np.arange(m.n, dtype=np.int64)*k//m.n
    p = canon(sp.csr_matrix((np.ones(m.n), (np.arange(m.n), ids)), shape=(m.n, k)))
    new, t = galerkin(m, p)
    perm = np.ascontiguousarray(order, dtype=np.int32)
    return Transfer(m, p, t, new, perm)


def construct(m, nmax, limit, c):
    levels = []
    left = limit
    for depth in range(15):
        if m.n <= nmax:
            return levels
        if m.n <= c.tail:
            t = tail_basis(m, left, nmax, 1.)
            if t is not None:
                return levels + [t]
        t = extension(m, c, left, nmax, deep=(depth > 0))
        if t is None:
            if not levels:
                return None
            t = last_resort(m, nmax)
            if 3*m.m + 2*t.p.nnz + t.new.n**2 > left:
                return None
            return levels + [t]
        left -= 3*m.m + 2*t.p.nnz
        levels.append(t)
        m = t.new
    return None


@dataclass(frozen=True)
class Sweep:
    nu: int = 1
    gamma: int = 1
    kind: str = "ssor"
    omega: float = 1.
    angle: float = .16


def count_work(levels, sched):
    w = levels[-1].new.n**2
    for t, s in zip(reversed(levels), reversed(sched)):
        w = (2*s.nu+1)*t.m.m + 2*t.p.nnz + s.gamma*w
    return w


def schedule(levels, limit, c, style=0):
    out = tuple(Sweep(omega=1. if t.spectral else c.omega) for t in levels)
    count = len(out)
    if style % 4 == 0:
        target = [5] + [3]*(count-1)
        actions = sorted([(i, k) for i in range(count) for k in range(target[i]-1)],
                         key=lambda v: (v[0] + 1.45*v[1], v[1]))
    elif style % 4 == 1:
        actions = [(i, k) for k in range(5) for i in range(count)]
    elif style % 4 == 2:
        actions = [(i, k) for k in range(4) for i in range(count-1, -1, -1)]
    else:
        actions = [(0, 0), (0, 1)] + [(i, k) for k in range(4) for i in range(count)]
    for i, _ in actions:
        if out[i].nu >= (6 if i else 5):
            continue
        temp = list(out)
        temp[i] = replace(temp[i], nu=temp[i].nu + 1)
        if count_work(levels, temp) <= limit:
            out = tuple(temp)
    return out


def normalized_upper(m):
    z = np.ones(m.n)
    a = abs(m.a)
    for _ in range(10):
        z = (a @ z) / m.d
        z /= max(np.max(z), 1e-90)
        np.maximum(z, 1e-90, out=z)
    return float(np.max((a @ z) / m.d / z)) * 1.000001


class Cycle:
    def __init__(self, levels, sched):
        self.levels = levels
        self.sched = sched
        end = levels[-1].new
        chol = la.cho_factor(end.a.toarray(), lower=True, check_finite=False)
        inv = la.cho_solve(chol, np.eye(end.n), check_finite=False)
        self.inv = np.ascontiguousarray(.5*(inv + inv.T))
        self.spec = (LevelSpec*len(levels))()
        self.buffers = []
        self.work = np.empty(sum(t.m.n + 2*t.new.n for t in levels), dtype=np.float64)
        for i, (t, s) in enumerate(zip(levels, sched)):
            if s.kind == "ssor":
                dinv, weights, kind = s.omega / t.m.d, None, 0
            elif s.kind == "l1_jacobi":
                dinv, weights, kind = 1. / t.m.ad, None, 1
            elif s.kind == "jacobi":
                dinv, weights, kind = s.omega / t.m.d, None, 1
            else:
                lmax = normalized_upper(t.m)
                lmin = s.angle * lmax
                roots = .5*(lmin + lmax) + .5*(lmax-lmin)*np.cos(
                    (2*np.arange(s.nu)+1)*np.pi / (2*s.nu))
                dinv, weights, kind = 1. / t.m.d, np.ascontiguousarray(1./roots), 1
            self.buffers.append((dinv, weights))
            self.spec[i] = LevelSpec(t.m.native, CSR.from_matrix(t.p), CSR.from_matrix(t.t),
                                     ip(t.perm), dp(dinv), dp(weights), t.m.n, t.new.n,
                                     kind, s.nu, s.gamma)

    def __call__(self, x):
        out = np.empty_like(x)
        LIB.apply_cycle(self.spec, len(self.levels), dp(self.inv), dp(x), dp(out), dp(self.work))
        return out

    def pre_error(self, x, level=0):
        x = np.ascontiguousarray(x)
        y = np.empty_like(x)
        ptr = ct.cast(ct.byref(self.spec, level*ct.sizeof(LevelSpec)), ct.POINTER(LevelSpec))
        LIB.smooth_error(ptr, dp(x), dp(y), 0)
        return y


def probe(m, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(m.n) / np.sqrt(m.d)
    sm = rng.standard_normal(m.n) / np.sqrt(m.d)
    for _ in range(10):
        sm -= .88 * (m.a @ sm) / m.ad
    x += .7 * np.linalg.norm(x) / max(1e-90, np.linalg.norm(sm)) * sm
    x += (np.linalg.norm(x) / np.linalg.norm(m.mode("relax"))) * m.mode("relax")
    return x


def assess(levels, sched, x0, iters=24, modes=0):
    """Estimate the condition number independently of output serialization."""
    m = levels[0].m
    k = min(iters, m.n)
    x = x0
    w = m.a @ x
    sig = math.sqrt(max(1e-90, float(x @ w)))
    v = np.empty((k, m.n))
    av = np.empty_like(v)
    v[0], av[0] = x/sig, w/sig
    d, off = np.zeros(k), np.zeros(k-1)
    try:
        cycle = Cycle(levels, sched)
    except la.LinAlgError:
        return (6., None) if modes else 6.
    for j in range(k):
        z = cycle(av[j])
        alpha = float(av[j] @ z)
        if not math.isfinite(alpha) or alpha <= 0.:
            return (6., None) if modes else 6.
        d[j] = alpha
        if j == k-1:
            break
        r = z - alpha*v[j]
        if j:
            r -= off[j-1]*v[j-1]
        r -= (av[:j+1] @ r) @ v[:j+1]
        r -= (av[:j+1] @ r) @ v[:j+1]
        ar = m.a @ r
        beta2 = float(r @ ar)
        if beta2 < 1e-28:
            k = j + 1
            break
        off[j] = math.sqrt(beta2)
        v[j+1], av[j+1] = r/off[j], ar/off[j]
    if k == 1:
        return (0., None) if modes else 0.
    if modes:
        eig, eigvec = la.eigh_tridiagonal(d[:k], off[:k-1], check_finite=False)
        if eig[0] <= 0.:
            return 6., None
        want = min(modes, k)
        x = eigvec[:, :want].T @ v[:k]
        return math.log10(eig[-1]/eig[0]), x
    eig = la.eigvalsh_tridiagonal(d[:k], off[:k-1], check_finite=False)
    if eig[0] <= 0.:
        return 6.
    return math.log10(eig[-1]/eig[0])


def fit_slow_modes(levels, s, pbase, nmax, limit, cfg, strength):
    """One constrained correction of the finest interpolation on its pattern."""
    t = levels[0]
    m, p, cf = t.m, t.p, t.cf
    if cf is None or t.spectral or not np.any(np.diff(p.indptr) > 1) or t.new.n > 2300:
        return None
    _, modes = assess(levels, s, pbase, 33, modes=9)
    if modes is None:
        return None
    cycle = Cycle(levels, s)
    y = np.ascontiguousarray(np.array([cycle.pre_error(x) for x in modes]).T)
    # Use actual energy-optimal coarse coordinates for the training probes.
    rc = t.t @ (m.a @ y)
    ac_lu = sla.splu(t.new.a.tocsc())
    yc = ac_lu.solve(rc)
    scaling = np.sqrt(m.n / np.maximum(1e-50, np.sum(m.d[:, None]*y*y, axis=0)))
    y *= scaling
    yc *= scaling
    pred = p @ yc
    res = m.a @ (y-pred)
    row = np.repeat(np.arange(m.n), np.diff(p.indptr))
    col = p.indices
    v = m.mode(cfg.mode)
    anchor = np.flatnonzero(cf >= 0)
    vc = np.empty(t.new.n)
    vc[cf[anchor]] = v[anchor]
    keep = (cf[row] < 0) & ((p.indptr[row+1] - p.indptr[row]) > 1)
    if not np.any(keep):
        return None
    rr, cc = row[keep], col[keep]
    # The variable list contains complete rows, including every nonzero slot
    # in each selected F row, so projection protects the positive prototype.
    idx = np.flatnonzero(keep)
    starts = np.r_[0, 1+np.flatnonzero(rr[1:] != rr[:-1])]
    considered = rr[starts]
    own = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rr)]))
    proto = vc[cc].copy()
    norm = np.add.reduceat(proto*proto, starts)
    proto /= np.sqrt(np.maximum(1e-90, norm[own]))
    basis = np.ascontiguousarray(yc[cc])
    d = m.d[rr]
    penalty = strength * d
    tmp = np.zeros_like(y)

    def proj(x):
        return x - proto * np.add.reduceat(x*proto, starts)[own]

    def hess(x):
        tmp[considered] = np.add.reduceat(x[:, None]*basis, starts, axis=0)
        z = m.a @ tmp
        return proj(penalty*x + np.einsum("ij,ij->i", z[rr], basis))

    b = proj(np.einsum("ij,ij->i", res[rr], basis))
    pivot = 1. / np.maximum(1e-100, np.add.reduceat(
        penalty + d*np.einsum("ij,ij->i", basis, basis), starts)[own])
    if np.any(~np.isfinite(b)):
        return None
    r = b.copy()
    u = pivot*r
    dd = float(r @ u)
    if not dd > 1e-100:
        return None
    delta = np.zeros(len(rr))
    gain0 = dd
    for _ in range(20):
        hu = hess(u)
        denom = float(u @ hu)
        if denom <= 0.:
            break
        alpha = dd/denom
        delta += alpha*u
        r -= alpha*hu
        er = float(r @ (pivot*r))
        if er < 3e-6*gain0:
            break
        u = pivot*r + (er/dd)*u
        dd = er
    p2 = p.copy()
    p2.data[idx] += .85*delta
    if np.any(~np.isfinite(p2.data)) or np.max(np.abs(p2.data)) > 20.:
        return None
    # Match the old represented prototype exactly to working precision.
    target = p @ vc
    mismatch = target - p2 @ vc
    p2.data[idx] += mismatch[rr]*vc[cc] / norm[own]
    new, pt = galerkin(m, canon(p2))
    top = Transfer(m, p2, pt, new, t.perm, cf)
    room = limit - 3*m.m - 2*p2.nnz
    if new.n <= nmax:
        result = [top]
    else:
        result = construct(new, nmax, room, cfg)
        if not result:
            return None
        result.insert(0, top)
    return result


def base_configs(m, gamma):
    lean = gamma < 10.
    deg = (m.m - m.n) / m.n
    seed = 19
    for r, w, order, tail in (
        (.18, 2, 0, 163), (.25, 3 if not lean else 2, 0, 170),
        (.13, 3 if not lean else 2, 2, 167), (.16, 3, 0, 142),
        (.21, 2, 2, 193), (.28, 3, 1, 170), (.11, 3, 4, 190),
        (.26, 2, 4, 130), (.20, 3, 6, 160), (.15, 4, 4, 136),
        (.12, 2, 4, 210), (.23, 2, 2, 185), (.17, 2, 1, 135)):
        yield Config(ratio=r, cap=w, ordering=order, tail=tail,
                     seed=seed, rule=(0 if deg > 7. else 1))
        seed += 1
        if seed in (21, 24, 28, 31):
            theta = {21:.72, 24:.58, 28:.84, 31:.48}[seed]
            yield Config(method="reserve", theta=theta, cap=2 if lean else 3,
                         ordering=0, seed=seed, rule=(2 if seed%2 else 1))
    for k in range(12):
        rr = (.20, .28, .33, .21, .31, .24)[k%6]
        method = ("rs", "facility", "clusters", "rs", "facility", "clusters")[k%6]
        strength = ("aff_dir", "aligned", "algebraic", "aff_bal", "aff_dir", "aff_bal")[k%6]
        yield Config(method=method, ratio=rr, theta=(.39 if k < 6 else .24),
                     cap=(2 if lean else 3)+(k%3==2), drop=(0.,.11,.22)[k%3],
                     strength=strength, priority=(k//6)*2, seed=35+k,
                     rad=2+(k%3!=1), rule=k%3, tail=165+(k%2)*35, refine=18,
                     ordering=(2*k+2)%8 if k%4 else 1,
                     omega=(1.06,1.17,.98)[k%3])
    for k in range(8):
        yield Config(method="reserve", theta=(.00,.31,.46,.58)[k%4],
                     cap=(3 if lean else 5)+(k%2), mass=(.63 if k<4 else .89),
                     ordering=(0, 2, 4, 0)[k%4], rule=(k//4)+1, seed=51+k,
                     tail=168, omega=1.08 if k%4 else 1.)
    for k in range(12 if deg > 6.5 else 6):
        yield Config(method="line", ratio=(.26,.34,.44,.21)[k%4], theta=(.21,.42,.13)[k%3],
                     cap=(2 if lean else 3)+(k%4==1), drop=(.0,.12,.22)[k%3],
                     strength=("aff_bal","aligned","algebraic")[k%3],
                     seed=59+k, rule=k%3, tail=180+(k%2)*30, refine=20,
                     ordering=(0,2,4,6)[k%4], omega=(1.04,1.16,1.22)[k%3])
    for k in range(15):
        target = (.48,.61,.73,.89,.66)[k%5] + (0. if lean else .33)
        yield Config(method=("facility","reserve","rs","facility","clusters")[k%5],
                     theta=(.40,.78,.28,.40,.40)[k%5],
                     ratio=(.20,.27,.24,.33,.36)[k%5],
                     cap=4+(k%3==1), drop=(.06,.13,.21)[k%3], fill=target,
                     strength=("aligned","aff_dir","aff_bal")[k%3],
                     seed=69+k, rule=k%3, tail=175+(k%2)*35, refine=18,
                     ordering=(0,2,4,0,6)[k%5], omega=(1.02,1.12,1.19)[k%3])
    if m.islands() is not None:
        for k in range(16):
            yield Config(method="facility" if k%4 else "reserve", island=True,
                         theta=(.57,.71,.80)[k%3], mode=("one","relax")[k%2],
                         ratio=(.18,.24,.30,.14)[k%4], cap=(3 if lean else 4)+(k%3==1),
                         drop=(.02,.12,.24)[k%3], fill=(.57,.73,.88,0.)[k%4],
                         strength=("aff_bal","aff_dir","aligned")[k%3], seed=89+k,
                         rule=k%3, tail=169+(k%2)*30, refine=20, priority=(k//4)%4,
                         ordering=(0,2,0,6)[k%4], omega=(1.1,1.18,1.22)[k%3])


def smooth_alternatives(levels, limit, cfg, best):
    seen = {best}

    def register(s):
        if s not in seen and count_work(levels, s) <= limit:
            seen.add(s)
            return s
        return None

    for style in (1, 2, 3):
        s = register(schedule(levels, limit, cfg, style))
        if s:
            yield s
    for i in range(min(3, len(best))):
        s0 = best[i]
        for w in (.88, 1.10, 1.24, 1.42):
            if levels[i].spectral and abs(w - 1.) > .25:
                continue
            temp = list(best)
            temp[i] = replace(s0, omega=w)
            s = register(tuple(temp))
            if s:
                yield s
        if s0.nu >= 2:
            temp = list(best)
            temp[i] = replace(s0, kind="chebyshev", angle=.13)
            s = register(tuple(temp))
            if s:
                yield s
        if i+1 < len(best):
            temp = list(best)
            temp[i] = replace(s0, gamma=2)
            for j in range(len(best)):
                while count_work(levels, temp) > limit and temp[j].nu > 1:
                    temp[j] = replace(temp[j], nu=temp[j].nu-1)
            s = register(tuple(temp))
            if s:
                yield s


def error_ritz(m, apply, x0, count=12):
    w = m.a @ x0
    z = math.sqrt(max(1e-90, x0 @ w))
    basis = np.empty((count, m.n))
    abasis = np.empty_like(basis)
    diag = np.zeros(count)
    off = np.zeros(count-1)
    basis[0], abasis[0] = x0/z, w/z
    used = count
    for i in range(count):
        r = apply(basis[i])
        diag[i] = r @ abasis[i]
        if i == count-1:
            break
        r -= (abasis[:i+1] @ r) @ basis[:i+1]
        r -= (abasis[:i+1] @ r) @ basis[:i+1]
        ar = m.a @ r
        beta = float(r @ ar)
        if beta <= 1e-27:
            used = i+1
            break
        off[i] = math.sqrt(beta)
        basis[i+1], abasis[i+1] = r/off[i], ar/off[i]
    if used == 1:
        return float(diag[0])
    return float(la.eigvalsh_tridiagonal(diag[:used], off[:used-1],
                                        check_finite=False)[-1])


def two_grid_frontier(levels, limit, s0, end):
    """Propose schedules using per-level exact-correction gains.

    In the error metric, a child gain b changes to 1-(1-b)**gamma.
    Multiplying a two-grid gain by this number is a conservative
    recursion if the two-grid gain is exact. Here we use Ritz estimates
    only to generate proposals and reevaluate the complete cycle.
    """
    wbase = [(3*t.m.m+2*t.p.nnz) for t in levels]
    bounds = []
    for i, t in enumerate(levels):
        if t.new.n > 2000 or time.monotonic() >= end:
            return []
        chol = sla.splu(t.new.a.tocsc(), permc_spec="MMD_AT_PLUS_A")
        m = t.m
        kd = min(6, max(1, 1+(limit-sum(wbase))//(2*m.m)))
        scales = [s0[i].omega if s0[i].kind == "ssor" else 1.]
        if not t.spectral:
            scales.append(1.16 if abs(scales[0]-1.) < .05 else 1.)
        x0 = probe(m, 2827+i)
        options = []
        for omega in scales:
            invd = np.ascontiguousarray(omega / m.d)
            spec = LevelSpec(m.native, CSR.from_matrix(t.p), CSR.from_matrix(t.t),
                             ip(t.perm), dp(invd), None, m.n, t.new.n, 0, 1, 1)

            def apply(x):
                y = np.empty_like(x)
                LIB.smooth_error(ct.byref(spec), dp(x), dp(y), 0)
                y -= t.p @ chol.solve(t.t @ (m.a @ y))
                out = np.empty_like(x)
                LIB.smooth_error(ct.byref(spec), dp(y), dp(out), 1)
                return out

            for nu in range(1, int(kd)+1):
                if time.monotonic() >= end:
                    return []
                spec.nu = nu
                q = error_ritz(m, apply, x0, count=13 if i < 2 else 9)
                options.append((nu, omega, float(np.clip(1.-q, 1e-7, 1.))))
        bounds.append(options)
    frontier = [(levels[-1].new.n**2, 1., ())]
    for i in range(len(levels)-1, -1, -1):
        t = levels[i]
        room = limit - sum(wbase[:i])
        costs = {}
        for w, bg, suffix in frontier:
            for nu, omega, gain in bounds[i]:
                for gamma in ((1,2) if i+1 < len(levels) else (1,)):
                    x = (2*nu+1)*t.m.m + 2*t.p.nnz + gamma*w
                    if x > room:
                        continue
                    eta = bg if gamma == 1 else bg*(2.-bg)
                    score = eta*gain
                    if x not in costs or score > costs[x][0]:
                        costs[x] = (score, (Sweep(nu=nu, omega=omega, gamma=gamma),) + suffix)
        frontier = []
        last = 0.
        for w, (gain, sc) in sorted(costs.items()):
            if gain > last + 1e-9:
                frontier.append((w, gain, sc))
                last = gain
    return [sc for _,_,sc in frontier[-6:][::-1]]


def suffix_candidates(levels, best_sched, cfg, nmax, limit, end):
    """Explore suffixes without spending another finest-level construction."""
    top = levels[0]
    m = top.new
    if m.n <= nmax:
        return
    room = limit - 3*top.m.m - 2*top.p.nnz
    rng = np.random.default_rng(513 + m.n)
    for i in range(19):
        if time.monotonic() >= end:
            return
        ratio = (.11, .15, .19, .24, .30, .38)[i%6]
        method = ("facility", "reserve", "clusters", "facility", "rs")[i%5]
        c = replace(cfg, method=method, seed=181+i, ratio=ratio, rule=i%3,
                    theta=(.44,.60,.77)[i%3], ordering=(0,2,8,9,4,i%8)[i%6],
                    cap=int(rng.integers(2,5)), mass=0., island=False,
                    strength=("aff_dir","aff_bal","aligned","algebraic")[i%4],
                    drop=(0.,.10,.21)[i%3], fill=(0.,.78,1.06)[i%3],
                    omega=(1.,1.14,1.26)[i%3], tail=(135,225,305,380)[i%4])
        try:
            sub = construct(m, nmax, room, c)
        except (ValueError, la.LinAlgError, FloatingPointError):
            continue
        if not sub:
            continue
        lv = [top] + sub
        sched = schedule(lv, limit, c, i%4)
        if count_work(lv, sched) <= limit:
            yield lv, sched
        if i%4 == 2:
            same = [best_sched[0]] + list(sched[1:])
            if count_work(lv, same) <= limit:
                yield lv, tuple(same)


def dirichlet_candidates(t, cfg, nmax, limit, end):
    """Rebuild a few sparse patterns from setup-only block harmonic solves."""
    m = t.m
    if t.cf is None or t.new.n < 2 or t.new.n > 1650:
        return
    nc = t.new.n
    fine = np.flatnonzero(t.cf < 0)
    cs = np.flatnonzero(t.cf >= 0)
    if fine.size == 0 or nc*fine.size > 6_000_000:
        return
    cs = cs[np.argsort(t.cf[cs])]
    fac = sla.splu(m.a[fine, :][:, fine].tocsc(), permc_spec="MMD_AT_PLUS_A")
    if fac.nnz * nc > 310_000_000:
        return
    rhs = m.a[fine, :][:, cs].tocsc()
    h = np.empty((fine.size, nc))
    for i in range(0, nc, 64):
        if time.monotonic() >= end:
            return
        j = min(i+64, nc)
        h[:, i:j] = fac.solve(-rhs[:, i:j].toarray(order="F"))
    if np.any(~np.isfinite(h)):
        return
    np.maximum(h, 0., out=h)
    ratio = t.new.m/m.m
    for cap, factor, mode in ((3, 1., "relax"), (5, .96, "one"), (4, .86, "short")):
        if time.monotonic() >= end:
            return
        cap = min(cap, nc)
        c = replace(cfg, cap=cap, fill=ratio*factor, drop=.04,
                    mode=mode, island=False, mass=0., refine=14)
        topk = np.argpartition(h, -cap, axis=1)[:, -cap:]
        values = np.take_along_axis(h, topk, axis=1)
        order = np.argsort(-values, axis=1)
        cols = np.full((m.n, cap), -1, dtype=np.int32)
        vals = np.zeros((m.n, cap), dtype=np.float64)
        cols[cs, 0], vals[cs, 0] = t.cf[cs], 1.
        cols[fine] = np.take_along_axis(topk, order, axis=1)
        vals[fine] = np.take_along_axis(values, order, axis=1)
        cols[vals <= 1e-14] = -1
        p, cf = supported_pattern(m, t.cf.copy(), nc, c, cols, vals)
        if p is None:
            continue
        ac, pt = galerkin(m, p)
        room = limit - 3*m.m - 2*p.nnz
        transfer = Transfer(m, p, pt, ac, cf_order(m, cf, c.ordering), cf)
        if ac.n <= nmax:
            cand = [transfer]
        else:
            sub = construct(ac, nmax, room, c)
            if not sub:
                continue
            cand = [transfer] + sub
        sch = schedule(cand, limit, c)
        if count_work(cand, sch) <= limit:
            yield cand, sch, c


def solve(m, nmax, gamma, end):
    limit = int(math.floor(gamma*m.m + 1e-8))
    v = probe(m, 7961)
    fallback = [last_resort(m, nmax)]
    fc = Config()
    fs = schedule(fallback, limit, fc)
    cache = [(assess(fallback, fs, v, 18), fallback, fs, fc)]
    for root_levels in root_choices(m, nmax, limit):
        ss = schedule(root_levels, limit, fc)
        cache.append((assess(root_levels, ss, v, 22), root_levels, ss, fc))
        cache.sort(key=lambda entry: entry[0])
    debug = bool(os.environ.get("AMG_TRACE"))
    configs = list(base_configs(m, gamma))
    max_trials = int(os.environ.get("AMG_TRIALS", "118"))
    rng = np.random.default_rng(2837)
    start_tune = end - 6.
    for i in range(max_trials):
        if i > 0 and time.monotonic() >= start_tune:
            break
        if i < len(configs):
            c = configs[i]
        else:
            elite = cache[int(rng.integers(min(len(cache), 3)))][3]
            t = i % 9
            c = replace(elite, seed=101+i)
            if t == 0:
                c = replace(c, ratio=float(np.clip(c.ratio*rng.choice([.77, 1.19]), .07, .38)),
                            theta=float(np.clip(c.theta + rng.choice([-.10, .08]), .28, .91)),
                            cap=int(np.clip(c.cap+rng.choice([-1, 0, 1]), 1, 5)))
            elif t == 1:
                c = replace(c, strength=str(rng.choice(["aff_dir", "aff_bal", "aff_sym", "aligned"])),
                            rad=int(rng.choice([2, 3, 4])), rule=int(rng.integers(0,3)))
            elif t == 2:
                c = replace(c, ordering=int(rng.integers(0,11)), omega=float(rng.choice([.98,1.13,1.26])))
            elif t == 3:
                c = replace(c, mode=str(rng.choice(["relax", "short", "one"])), refine=22)
            elif t == 4:
                c = replace(c, tail=int(rng.choice([108, 145, 185, 230, 275])), tune=2)
            elif t == 5:
                c = replace(c, ratio=float(rng.uniform(.095, .36)), cap=int(rng.choice([2,3,4])),
                            method="facility", rule=int(rng.integers(0,3)))
            elif t == 6:
                c = replace(c, drop=float(rng.choice([.0, .08, .17, .27, .40])),
                            priority=int(rng.integers(4)))
            elif t == 7:
                c = replace(c, method=str(rng.choice(["rs","clusters","facility"])),
                            strength=str(rng.choice(["aff_dir","aff_bal","algebraic","aligned"])))
            else:
                c = replace(c, cap=int(np.clip(c.cap+rng.choice([-1,1,2]),2,6)),
                            drop=float(rng.choice([.03, .08, .17, .27])),
                            tune=int(rng.integers(4)))
        try:
            levels = construct(m, nmax, limit, c)
        except (ValueError, la.LinAlgError, FloatingPointError):
            continue
        if not levels:
            continue
        s = schedule(levels, limit, c, c.tune)
        score = assess(levels, s, v, 22)
        if debug:
            print(f"{i:2d} {score:.5f} work={count_work(levels,s)/m.m:.4f} "
                  f"n={[t.new.n for t in levels]} a={[t.new.m for t in levels]} "
                  f"s={[t.nu for t in s]} {c}", file=sys.stderr)
        if score < 5.8:
            cache.append((score, levels, s, c))
            cache.sort(key=lambda entry: entry[0])
            cache = cache[:5]
    best = None
    finalists = list(cache[:4])
    validated = []
    for item in finalists:
        if best is not None and time.monotonic() > end - .1:
            break
        _, levels, s, c = item
        score = assess(levels, s, v, 40)
        validated.append((score, levels, s, c))
        if best is None or score < best[0]:
            best = score, levels, s, c
    assert best is not None
    incumbent = best
    suffix_end = min(time.monotonic()+1.8, end-3.5)
    for _, layout, prior, cfg in [best] + finalists[:1]:
        for repl, sc in suffix_candidates(layout, prior, cfg, nmax, limit, suffix_end):
            if time.monotonic() >= suffix_end:
                break
            score = assess(repl, sc, v, 25)
            if score < best[0] + .0015:
                score = assess(repl, sc, v, 40)
                if score < best[0]:
                    best = score, repl, sc, cfg
    harmonic_end = min(time.monotonic()+1.1, end-2.5)
    if time.monotonic() < harmonic_end:
        _, l0, _, c0 = best
        try:
            for cand, sc, c1 in dirichlet_candidates(l0[0], c0, nmax, limit, harmonic_end):
                if time.monotonic() >= harmonic_end:
                    break
                score = assess(cand, sc, v, 40)
                if score < best[0]:
                    best = score, cand, sc, c1
        except (la.LinAlgError, RuntimeError, ValueError):
            pass
    # Candidate adjustment is optional; a trial never replaces the previous
    # hierarchy without a separate, larger Ritz check of the entire cycle.
    for _, l0, s0, c0 in [best] + finalists[:2]:
        if time.monotonic() >= end - 1.85:
            break
        for weight in (.65, 2.15):
            if time.monotonic() >= end - 1.55:
                break
            try:
                fitted = fit_slow_modes(l0, s0, v, nmax, limit, c0, weight)
            except (la.LinAlgError, RuntimeError, ValueError):
                continue
            if not fitted:
                continue
            sched = schedule(fitted, limit, c0, c0.tune)
            if count_work(fitted, sched) > limit:
                continue
            score = assess(fitted, sched, v, 40)
            if score < best[0]:
                if debug:
                    print(f"slow-mode refinement: {best[0]:.5f} -> {score:.5f}", file=sys.stderr)
                best = score, fitted, sched, c0
    for _, l0, s0, c0 in [best] + finalists[:2]:
        if time.monotonic() >= end - 1.5:
            break
        try:
            proposals = two_grid_frontier(l0, limit, s0, end-.9)
        except (la.LinAlgError, ValueError, RuntimeError):
            continue
        for new in proposals:
            if time.monotonic() >= end - .75:
                break
            score = assess(l0, new, v, 40)
            if score < best[0]:
                best = score, l0, new, c0
    _, levels, s, c = best
    if levels[0].cf is not None:
        used = time.monotonic()
        for ord0 in (8, 9, 10, 2, 6, 4, 0):
            if time.monotonic() >= min(used+.85, end-.25):
                break
            first = levels[0]
            perm = cf_order(m, first.cf, ord0)
            if np.array_equal(first.perm, perm):
                continue
            layout = [replace(first, perm=perm)] + levels[1:]
            score = assess(layout, s, v, 40)
            if score < best[0]:
                best = score, layout, s, c
    _, levels, s, c = best
    for alt in smooth_alternatives(levels, limit, c, s):
        if time.monotonic() > end - .64:
            break
        score = assess(levels, alt, v, 32)
        if score <= best[0] + .0002:
            score = assess(levels, alt, v, 40)
            if score < best[0]:
                best = score, levels, alt, c
    if time.monotonic() < end - .34:
        witness = probe(m, 45781)
        shortlist = [best, incumbent] + sorted(validated, key=lambda q: q[0])[:3]
        unique = set()
        checked = None
        for score, layout, sc, cfg in shortlist:
            if time.monotonic() >= end - .12:
                break
            key = (id(layout), sc)
            if key in unique:
                continue
            unique.add(key)
            score = max(score, assess(layout, sc, witness, 57))
            if checked is None or score < checked[0]:
                checked = score, layout, sc, cfg
        if checked is not None:
            best = checked
    if debug:
        print("selected", best[0], [t.new.n for t in best[1]], best[2], best[3], file=sys.stderr)
    return best[1], best[2]


def serialize(levels, sched, path):
    arrays = {"num_levels": np.int64(len(levels))}
    meta = []
    for i, (t, s) in enumerate(zip(levels, sched)):
        p = t.p
        b = f"P_{i}_"
        arrays[b+"data"] = p.data
        arrays[b+"indices"] = p.indices
        arrays[b+"indptr"] = p.indptr
        arrays[b+"shape"] = np.array(p.shape, dtype=np.int64)
        item = {"smoother": s.kind, "gamma": s.gamma}
        if s.kind == "ssor":
            arrays[f"perm_{i}"] = t.perm
            item.update(nu=s.nu, omega=s.omega)
        elif s.kind == "chebyshev":
            lmax = normalized_upper(t.m)
            item.update(degree=s.nu, nu=1, lmax=lmax, lmin=s.angle*lmax)
        else:
            item.update(nu=s.nu, omega=s.omega)
        meta.append(item)
    arrays["meta_json"] = np.array(json.dumps({"levels": meta}, separators=(",", ":")))
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def main():
    args = sys.argv[1:]
    restricted = bool(args and args[0] == "--root")
    if restricted:
        args = args[1:]
    if len(args) != 2:
        sys.exit("usage: ./run.sh input.npz output.npz")
    with np.load(args[0], allow_pickle=False) as z:
        shape = tuple(int(a) for a in z["A_shape"])
        a = canon(sp.csr_matrix((z["A_data"], z["A_indices"], z["A_indptr"]), shape=shape))
        nmax = int(z["n_coarse_max"].item())
        gamma = float(z["gamma_max"].item())
        tlim = float(z["time_limit_s"].item()) if "time_limit_s" in z.files else 30.
    seconds = float(os.environ.get("AMG_SECONDS", "24"))
    m = Matrix(a)
    if restricted:
        limit = int(math.floor(gamma*m.m + 1e-8))
        v = probe(m, 4672)
        pick = None
        cfg = Config()
        for levels in root_choices(m, nmax, limit):
            for style in (0, 1, 2):
                sc = schedule(levels, limit, cfg, style)
                score = assess(levels, sc, v, 36)
                if pick is None or score < pick[0]:
                    pick = score, levels, sc
        if pick is None:
            sys.exit("no budget-feasible root hierarchy")
        _, levels, sched = pick
    else:
        levels, sched = solve(m, nmax, gamma, START+min(seconds, tlim-3.5))
    serialize(levels, sched, args[1])


if __name__ == "__main__":
    main()
