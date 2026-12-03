"""Build a work-budgeted, strictly Galerkin hierarchy from a CSR matrix."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from weakref import WeakKeyDictionary

START = time.monotonic()

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee, connected_components
from scipy.sparse.linalg import splu
from spectral import smooth_samples, fit_rows, embedded_groups, ideal_template, local_basis, improve_seeds
from lattice import recover, transfer, axis_positions, semi_template
from paths import path_cover, line_transfer, line_order


I32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
F64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")

class SparseView(ct.Structure):
    _fields_ = [("n", ct.c_int), ("m", ct.c_int), ("ptr", ct.c_void_p),
                ("idx", ct.c_void_p), ("data", ct.c_void_p)]

    @classmethod
    def from_csr(cls, a):
        return cls(*a.shape, a.indptr.ctypes.data, a.indices.ctypes.data, a.data.ctypes.data)


class CycleView(ct.Structure):
    _fields_ = [("a", SparseView), ("p", SparseView), ("pt", SparseView),
                ("kind", ct.c_int), ("nu", ct.c_int), ("gamma", ct.c_int),
                ("perm", ct.c_void_p), ("parameters", ct.c_void_p)]


def load_native():
    here = Path(__file__).resolve().parent
    built = here / "amgcore.so"
    if built.is_file():
        lib = ct.CDLL(str(built))
    else:
        with tempfile.TemporaryDirectory(prefix="galerkin-amg-", dir="/tmp") as tmp:
            built = Path(tmp) / "amgcore.so"
            subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=c++17", "-shared", "-fPIC",
                            str(here / "native.cpp"), "-o", str(built)], check=True)
            lib = ct.CDLL(str(built))
    i, f, v = I32, F64, ct.c_int
    lib.gs.argtypes = [v, i, i, f, i, f, f, f, v, v]
    lib.gs.restype = None
    lib.gs_panel.argtypes = [v, v, i, i, f, i, f, f, v]
    lib.gs_panel.restype = None
    lib.energy.argtypes = [v, v, i, i, f, f, i, i, i, f, f, v, ct.c_double]
    lib.energy.restype = None
    lib.matching.argtypes = [v, i, i, f, i, i, v, ct.c_double, v, i]
    lib.matching.restype = v
    lib.balanced_order.argtypes = [v, i, i, f, f, i, ct.c_double, v, i]
    lib.balanced_order.restype = None
    lib.amg_lanczos.argtypes = [ct.POINTER(CycleView), v, v, ct.c_void_p, f, v, v, f, f]
    lib.amg_lanczos.restype = v
    return lib


def csr(a):
    a = sp.csr_matrix(a, dtype=np.float64)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    a.indptr = np.ascontiguousarray(a.indptr, dtype=np.int32)
    a.indices = np.ascontiguousarray(a.indices, dtype=np.int32)
    a.data = np.ascontiguousarray(a.data, dtype=np.float64)
    return a


def triple(a, p):
    # Keep exactly the same parenthesization and CSR ordering as the verifier.
    pt = csr(p.T)
    ac = pt @ a @ p
    return csr(0.5 * (ac + ac.T))


def indicator(g, nc):
    n = len(g)
    return sp.csr_matrix((np.ones(n), g.copy(), np.arange(n + 1, dtype=np.int32)),
                         shape=(n, nc))


def arr_i(v):
    return np.ascontiguousarray(v, dtype=np.int32)


class Level:
    def __init__(self, a):
        self.a = a
        self.n = a.shape[0]
        self.rows = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(a.indptr))
        self.cols = a.indices
        self.off = self.rows != self.cols
        self.w = np.maximum(-a.data, 0.)
        self.w[~self.off] = 0.
        self.d = a.diagonal()
        self.inv = 1. / self.d
        self.pin = np.maximum(np.asarray(a.sum(axis=1)).ravel(), 0.)
        self.mx = np.zeros(self.n)
        np.maximum.at(self.mx, self.rows, self.w)
        self.mx = np.maximum(self.mx, self.d * 1.e-24)
        self.rcm = arr_i(reverse_cuthill_mckee(a, symmetric_mode=True))
        self.deg = np.bincount(self.rows, self.off.astype(float), minlength=self.n)
        self._vectors = None
        self.coords = None
        self.axes = None

    def affinity(self, rng):
        if self._vectors is not None:
            return self._vectors
        a, d = self.a, self.d
        v = rng.normal(size=(self.n, 10)) / np.sqrt(d)[:, None]
        v *= np.sqrt(np.median(d))
        l1 = np.asarray(abs(a).sum(axis=1)).ravel()
        for k in range(13):
            v -= 1.25 * (a @ v) / l1[:, None]
        self._vectors = v
        return v


def match(level, score, sizes, cap, attach, theta):
    a, r, c = level.a, level.rows, level.cols
    strong_degree = np.bincount(r, (score > max(theta, 0.10)).astype(float), minlength=level.n)
    ranks = np.empty(level.n)
    ranks[level.rcm] = np.arange(level.n)
    order = arr_i(np.lexsort((ranks, strong_degree)))
    g = np.empty(level.n, dtype=np.int32)
    nc = LIB.matching(level.n, a.indptr, c, np.ascontiguousarray(score), order, sizes,
                      cap, theta, int(attach), g)
    return g, nc


def aggregate(lev, passes, mode, rng, attach):
    l = lev
    g = np.arange(lev.n, dtype=np.int32)
    sizes = np.ones(lev.n, dtype=np.int32)
    for k in range(passes):
        r, c, w = l.rows, l.cols, l.w
        lo, hi = np.minimum(l.mx[r], l.mx[c]), np.maximum(l.mx[r], l.mx[c])
        if mode == "aff":
            v = l.affinity(rng)
            norm = np.sum(v*v, axis=1)
            aff = np.abs(np.einsum("ij,ij->i", v[r], v[c]))
            aff = aff / np.sqrt(norm[r]*norm[c] + 1.e-60)
            score = (w / hi)**0.35 * (w / lo)**0.15 * (0.12 + 0.88 * aff**5)
        elif mode == "raw":
            score = w / lo
        elif mode == "max":
            score = w / hi
        elif mode == "diag":
            score = w * np.sqrt(l.inv[r]*l.inv[c])
        else:
            score = w / np.sqrt(lo * hi)
        th = {"raw": 0.05, "max": 0.01, "diag": 0.007}.get(mode, 0.013)
        # At the later passes leave inexpensive singletons only if every coupling is weak.
        if k > 1:
            th *= 0.3
        coarse, nc = match(l, score, sizes, (3 if attach else 2) << k, attach, th)
        g = coarse[g]
        if nc == l.n or nc <= 12:
            break
        if k + 1 < passes:
            sizes = arr_i(np.bincount(coarse, weights=sizes, minlength=nc))
            l = Level(triple(l.a, indicator(coarse, nc)))
    return g, nc


def spectral_aggregate(lev, passes, v, cap, strength, attach=True):
    l = lev
    g = np.arange(lev.n, dtype=np.int32)
    sizes = np.ones(lev.n, dtype=np.int32)
    mass = np.sqrt(lev.d / np.median(lev.d))
    mass = np.clip(mass, .032, 32.)
    for k in range(passes):
        r, c, w = l.rows, l.cols, l.w
        vn = np.einsum("ij,ij->i", v, v)
        diff = v[r] - v[c]
        rel = np.einsum("ij,ij->i", diff, diff)/(vn[r]+vn[c]+1.e-50)
        scale = np.maximum(l.mx[r], l.mx[c])
        q = (w/scale)**strength * .055/(.055+rel)
        coarse, nc = match(l, q, sizes, cap << k, attach, .009 * (.5 if k >= 2 else 1.))
        g = coarse[g]
        if nc == l.n or nc <= 12:
            break
        if k + 1 < passes:
            sizes = arr_i(np.bincount(coarse, weights=sizes, minlength=nc))
            vn = np.zeros((nc, v.shape[1]))
            np.add.at(vn, coarse, v * mass[:, None])
            mass = np.bincount(coarse, weights=mass, minlength=nc)
            v = vn / mass[:, None]
            l = Level(triple(l.a, indicator(coarse, nc)))
    return g, nc


def mass_aggregate(lev, passes, theta, cap=2, mix=.72, panel=None):
    lv = lev
    g = np.arange(lev.n, dtype=np.int32)
    sz = np.ones(lev.n, dtype=np.int32)
    mass = lv.d.copy()
    for k in range(passes):
        r, c, w = lv.rows, lv.cols, lv.w
        den = np.sqrt(mass[r]*mass[c])
        base = w / np.sqrt(lv.mx[r]*lv.mx[c])
        score = base**(1.-mix) * (w/den)**mix
        if panel is not None:
            d = panel[r]-panel[c]
            tv = np.einsum("ij,ij->i", d, d)
            vn = np.einsum("ij,ij->i", panel, panel)
            score *= .10 / (.10 + tv / (vn[r]+vn[c]+1.e-40))
        c2, nc = match(lv, score, sz, cap << k, True, theta)
        g = c2[g]
        if nc == lv.n or nc <= 9:
            break
        if k + 1 < passes:
            sz = arr_i(np.bincount(c2, weights=sz, minlength=nc))
            m2 = np.bincount(c2, weights=mass, minlength=nc)
            if panel is not None:
                p2 = np.zeros((nc, panel.shape[1]))
                np.add.at(p2, c2, mass[:, None]*panel)
                panel = p2 / m2[:, None]
            mass = m2
            lv = Level(triple(lv.a, indicator(c2, nc)))
    return g, nc


def smooth_panel(lev, panel, rank, omega, nu):
    x = np.array(panel, dtype=np.float64, order="C", copy=True)
    a = lev.a
    LIB.gs_panel(lev.n, x.shape[1], a.indptr, a.indices, a.data,
                 arr_i(rank), omega*lev.inv, x.ravel(), nu)
    return x


def anchors(lev, groups, nc):
    inside = lev.w * (groups[lev.rows] == groups[lev.cols])
    local = np.bincount(lev.rows, inside, minlength=lev.n)
    ratio = local / lev.d
    order = np.lexsort((lev.d, ratio))
    seed = np.empty(nc, dtype=np.int32)
    seed[groups[order]] = order
    return seed


def truncate(p, cap, tol=0., force=None):
    """Select the largest entries per row, optionally retaining a specified column."""
    p = csr(p)
    if p.nnz == 0:
        return p
    n = p.shape[0]
    r = np.repeat(np.arange(n, dtype=np.int32), np.diff(p.indptr))
    score = np.abs(p.data)
    if force is not None:
        score = score.copy()
        score[p.indices == force[r]] += 1.e6
    peak = np.zeros(n)
    np.maximum.at(peak, r, np.abs(p.data))
    idx = np.lexsort((-score, r))
    rank = np.arange(p.nnz) - p.indptr[r[idx]]
    keep = idx[(rank < cap) & ((np.abs(p.data[idx]) >= tol * peak[r[idx]]) |
                               (rank == 0) | (score[idx] > 1.e5))]
    return csr(sp.csr_matrix((p.data[keep], (r[keep], p.indices[keep])), shape=p.shape))


def normalize(p, target):
    s = np.asarray(p.sum(axis=1)).ravel()
    p.data *= np.repeat(np.divide(target, s, out=np.ones_like(s), where=s != 0.),
                        np.diff(p.indptr))
    return p


def prolong(lev, g, nc, method, cap, alpha, steps, opts=0, pin=False):
    a = lev.a
    t = indicator(g, nc)
    if method == "ua":
        return t, None
    seed = anchors(lev, g, nc)
    is_seed = np.zeros(lev.n, dtype=bool)
    is_seed[seed] = True
    r, c, w = lev.rows, lev.cols, lev.w
    diag_damp = a.diagonal() if pin else np.maximum(
        np.bincount(r, w, minlength=lev.n), 1.e-20 * lev.d)
    z = csr(sp.csr_matrix((w / diag_damp[r], c.copy(), a.indptr.copy()), shape=a.shape))
    target = np.ones(lev.n)
    if pin:
        target = np.clip((1. - 0.8 * lev.pin / lev.d), 0.15, 1.)
        if method == "root":
            target[is_seed] = 1.
    p = t
    if method == "root":
        # The rows selected as coarse degrees of freedom remain injection rows.
        fixed = sp.diags(is_seed.astype(float), format="csr")
        free = sp.diags((~is_seed).astype(float), format="csr")
        z = csr(free @ z)
        hold = (1.-alpha) * free
        fixed_t = csr(fixed @ t)
        for k in range(steps):
            p = csr(alpha * (z @ p) + hold @ p + fixed_t)
            p = normalize(truncate(p, cap + (k + 1 < steps), 1.e-5, g), target)
    else:
        for k in range(steps):
            p = normalize(truncate((1.-alpha)*p + alpha*(z @ p), cap + (k+1 < steps),
                                   5.e-4, g if method == "keep" else None), target)
    if opts:
        p = p.copy()
        LIB.energy(lev.n, nc, a.indptr, a.indices, a.data, lev.inv, lev.rcm, p.indptr,
                   p.indices, p.data, target, abs(opts), float(opts > 0))
        p = normalize(truncate(p, cap, 2.e-4), target)
    return p, seed


SSA = "ssor"
CHEB = "chebyshev"
JAC = "l1_jacobi"


@dataclass(frozen=True)
class Cfg:
    nu: int = 1
    gamma: int = 1
    omega: float = 1.12
    order: str = "rcm"
    kind: str = SSA
    lo: float = 0.23
    hi: float = 2.0


@dataclass
class Link:
    level: Level
    p: sp.csr_matrix
    seeds: np.ndarray | None = None

    def __post_init__(self):
        self.pt = csr(self.p.T)
        if self.seeds is not None:
            is_seed = np.zeros(self.level.n, dtype=bool)
            is_seed[self.seeds] = True
            rc = self.level.rcm
            self.cf = arr_i(np.r_[rc[is_seed[rc]], rc[~is_seed[rc]]])
        else:
            self.cf = self.level.rcm
        self._inv = {}
        self._views = tuple(SparseView.from_csr(z) for z in (self.level.a, self.p, self.pt))

    def perm(self, order):
        if order == "cf":
            return self.cf
        if order == "rev":
            return self.level.rcm[::-1].copy()
        if order == "fc":
            return self.cf[::-1].copy()
        if order == "hi":
            return arr_i(np.argsort(-self.level.deg, kind="stable"))
        if order in ("balance", "balance2"):
            l = self.level
            if not hasattr(l, "_balanced"):
                l._balanced = {}
            if order not in l._balanced:
                p = np.empty(l.n,dtype=np.int32)
                a = l.a
                init = l.rcm if order == "balance" else l.rcm[::-1].copy()
                LIB.balanced_order(l.n,a.indptr,a.indices,a.data,l.inv,init,
                                   .56 if order == "balance" else .66,3,p)
                l._balanced[order] = p
            return l._balanced[order]
        if order in ("line", "lrev", "lcf") and hasattr(self, "line_rank"):
            p = self.line_rank
            if order == "lrev":
                return p[::-1].copy()
            if order == "lcf" and self.seeds is not None:
                kept = np.zeros(self.level.n,dtype=bool)
                kept[self.seeds] = True
                return arr_i(np.r_[p[kept[p]],p[~kept[p]]])
            return p
        if order in ("lex", "lex2") and self.level.coords is not None:
            coords = self.level.coords
            if order == "lex2":
                coords = np.roll(coords, 1, axis=1)
            return arr_i(np.lexsort(coords.T))
        if order in ("srcm", "scf", "srev"):
            if not hasattr(self, "_strong"):
                l = self.level
                q = csr(sp.csr_matrix((l.w * (l.w >= .36*np.sqrt(l.mx[l.rows]*l.mx[l.cols])),
                                       l.cols.copy(), l.a.indptr.copy()), shape=l.a.shape))
                self._strong = arr_i(reverse_cuthill_mckee(q, symmetric_mode=True))
            if order == "scf" and self.seeds is not None:
                flag = np.zeros(self.level.n, dtype=bool)
                flag[self.seeds] = True
                return arr_i(np.r_[self._strong[flag[self._strong]],
                                  self._strong[~flag[self._strong]]])
            if order == "srev":
                return self._strong[::-1].copy()
            return self._strong
        return self.level.rcm

    def work(self, c):
        return (2*c.nu + 1)*self.level.a.nnz + 2*self.p.nnz

    def params(self, config):
        key = config.kind, config.omega, config.order, config.nu, config.lo, config.hi
        if key not in self._inv:
            if config.kind == SSA:
                self._inv[key] = config.omega*self.level.inv, self.perm(config.order)
            elif config.kind == CHEB:
                th = (2.*np.arange(config.nu) + 1.) * np.pi / (2.*config.nu)
                eig = .5*(config.hi+config.lo) + .5*(config.hi-config.lo)*np.cos(th)
                self._inv[key] = self.level.inv[None, :] / eig[:, None], None
            else:
                l1 = 1. / np.asarray(abs(self.level.a).sum(axis=1)).ravel()
                self._inv[key] = np.tile(l1, (config.nu, 1)), None
        return self._inv[key]

    def view(self, config):
        v, perm = self.params(config)
        return CycleView(*self._views, int(perm is None), config.nu, config.gamma,
                         perm.ctypes.data if perm is not None else None, v.ctypes.data)

    def apply(self, b, x, config, backwards):
        a = self.level.a
        ds, order = self.params(config)
        if config.kind == SSA:
            LIB.gs(self.level.n, a.indptr, a.indices, a.data, order, ds,
                   b, x, config.nu, int(backwards))
        else:
            for d in (ds[::-1] if backwards else ds):
                x += d * (b - a @ x)
        return x


@dataclass
class Hierarchy:
    links: list[Link]
    last: Level
    configs: tuple[Cfg, ...]

    def __post_init__(self):
        if not hasattr(self.last, "inverse"):
            a = self.last.a.toarray()
            f = la.cho_factor(a, lower=True, check_finite=True)
            d = la.cho_solve(f, np.eye(self.last.n), check_finite=False)
            self.last.inverse = np.ascontiguousarray(.5*(d+d.T))
        self.solve_coarse = self.last.inverse

    def work(self, k=0):
        w = self.last.n**2
        for l, c in zip(self.links[k:][::-1], self.configs[k:][::-1]):
            w = l.work(c) + c.gamma*w
        return w

    def cycle(self, b, k=0):
        if k == len(self.links):
            return self.solve_coarse @ b
        link, config = self.links[k], self.configs[k]
        x = link.apply(b, np.zeros_like(b), config, False)
        r = link.pt @ (b - link.level.a @ x)
        e = self.cycle(r, k+1)
        if config.gamma == 2 and k+1 < len(self.links):
            e += self.cycle(r - (self.links[k+1].level.a @ e), k+1)
        x += link.p @ e
        return link.apply(b, x, config, True)

    def estimate(self, start, iters, k=0, full=False):
        views = (CycleView * (len(self.links)-k))(*[
            link.view(cfg) for link, cfg in zip(self.links[k:], self.configs[k:])])
        ta = np.empty(iters)
        tb = np.empty(max(0, iters-1))
        steps = LIB.amg_lanczos(views, len(views), self.last.n, self.solve_coarse.ctypes.data,
                               start, iters, int(full), ta, tb)
        if steps == 0:
            return math.inf, 0.
        ev = la.eigvalsh_tridiagonal(ta[:steps], tb[:steps-1], check_finite=False)
        lam = max(float(ev[0]), 1.e-12)
        return max(float(ev[-1])/lam, 1.), lam

    def estimate_reference(self, start, iters, k=0, full=False, modes=0):
        a = self.links[k].level.a
        lam = 1.
        u = np.array(start, dtype=np.float64, copy=True, order="C")
        a_u = a @ u
        norm = math.sqrt(max(float(u @ a_u), 1.e-100))
        u /= norm
        a_u /= norm
        old, old_beta = 0., 0.
        alphas, betas = [], []
        full = full or modes > 0
        if full:
            basis = np.empty((len(u), iters), order="F")
            abasis = np.empty_like(basis, order="F")
        for j in range(iters):
            z = self.cycle(a_u, k)
            al = float(a_u @ z)
            alphas.append(al)
            v = z - al*u - old_beta*old
            if full:
                basis[:, j] = u
                abasis[:, j] = a_u
                v -= basis[:, :j+1] @ (abasis[:, :j+1].T @ v)
            av = a @ v
            bn = float(v @ av)
            if bn < 2.e-25 or j+1 == iters:
                break
            beta = math.sqrt(bn)
            betas.append(beta)
            old_beta, old, u, a_u = beta, u, v / beta, av / beta
        if modes:
            m = min(modes,len(alphas))
            e, x = la.eigh_tridiagonal(alphas,betas,select="i",select_range=(0,m-1),
                                       check_finite=False)
            return e, basis[:, :len(alphas)] @ x
        ev = la.eigvalsh_tridiagonal(alphas, betas, check_finite=False)
        lam = max(float(ev[0]), 1.e-12)
        return max(float(ev[-1]) / lam, 1.), lam


def dense_modes(level, cfg):
    a = level.a.toarray()
    n = level.n
    l = la.cholesky(a, lower=True, check_finite=False)
    p = level.rcm
    lo = np.tril(a[np.ix_(p,p)], k=-1) + np.diag(level.d[p] / cfg.omega)
    t = np.empty_like(l)
    t[p, :] = la.solve_triangular(lo, l[p, :], lower=True, check_finite=False)
    f = np.eye(n) - l.T @ t
    if cfg.nu > 1:
        f = np.linalg.matrix_power(f, cfg.nu)
    _, u = la.eigh(f @ f.T, subset_by_index=(max(0, n-72), n-1), check_finite=False)
    pd = la.solve_triangular(l.T, u[:, ::-1], lower=False, check_finite=False)
    return np.ascontiguousarray(pd)


def sure_fallback(lev, max_n):
    # A single constant column per part is inexpensive even for a very dense
    # quotient. This is only used if every competitive candidate is rejected.
    target = min(lev.n - 1, max_n)
    g = np.empty(lev.n, dtype=np.int32)
    g[lev.rcm] = np.arange(lev.n, dtype=np.int32) * target // lev.n
    p = indicator(g, target)
    low = Level(triple(lev.a, p))
    try:
        return Hierarchy([Link(lev, p)], low, (Cfg(),))
    except (ValueError, la.LinAlgError):
        i = int(np.argmax(lev.d))
        p = csr(sp.csr_matrix(([1.], ([i], [0])), shape=(lev.n, 1)))
        return Hierarchy([Link(lev, p)], Level(triple(lev.a, p)), (Cfg(omega=1.),))


class Search:
    def __init__(self, a, max_n, work, stop):
        self.fine = Level(a)
        self.max_n = max_n
        self.budget = work
        self.stop = stop
        self.rng = np.random.default_rng(1661)
        self.probes = WeakKeyDictionary()
        self.debug = bool(os.environ.get("AMG_DEBUG"))
        self.best = sure_fallback(self.fine, max_n)
        self.score = math.inf
        self.pool = []
        self.tail_cache = {}
        self.transfer_cache = {}
        self.small_cache = {}

    def probe(self, lev):
        if lev not in self.probes:
            rng = np.random.default_rng(143393 + lev.n*7 + lev.a.nnz*3)
            v = rng.normal(size=lev.n) / np.sqrt(lev.d)
            # Mix a balanced random direction and a relaxed one. A pure random
            # start can substantially underestimate a localized slow mode.
            x = rng.normal(size=lev.n) / np.sqrt(lev.d)
            inv = 1.15/np.asarray(abs(lev.a).sum(axis=1)).ravel()
            for _ in range(10):
                x -= inv*(lev.a@x)
            scale = np.sqrt(max(x@(lev.a@x), 1.e-50))
            v = 0.4*v / np.sqrt(lev.n) + x / scale
            self.probes[lev] = v
        return self.probes[lev]

    def push(self, h, name, steps=16, collect=True):
        if h.work() > self.budget:
            return math.inf
        s, _ = h.estimate(self.probe(self.fine), steps)
        if not math.isfinite(s):
            return math.inf
        if collect:
            self.pool.append((s, h, name))
        if s < self.score:
            self.score, self.best = s, h
            if self.debug:
                print(f"{name}: k={s:.5f} work={h.work()/self.fine.a.nnz:.3f} "
                      f"levels={[l.p.shape for l in h.links]} cfg={h.configs}",
                      file=sys.stderr)
        return s

    def coarse_points(self, lev, rng):
        for passes, mode, att in [(2, "mix", True), (2, "aff", True), (3, "mix", False),
                                  (3, "raw", True), (4, "mix", True), (5, "raw", True)]:
            if time.monotonic() > self.stop:
                break
            g, nc = aggregate(lev, passes, mode, rng, att)
            if 0 < nc < lev.n:
                yield g, nc

    def tail(self, lev, budget):
        key = lev, budget
        if key not in self.tail_cache:
            self.tail_cache[key] = self._tail(lev, budget)
        return self.tail_cache[key]

    def _extension_templates(self, lev):
        if lev.coords is not None:
            dim = lev.coords.shape[1]
            schedule = [((2,)*dim, (0,)*dim),((3,)*dim, (0,)*dim),((2,)*dim,(1,)*dim)]
            if lev.axes is not None and dim == 2:
                schedule += [((3,1),(0,0)),((1,3),(0,0))]
            for step, off in schedule:
                t = transfer(lev.coords, step, off, "simplex", lev.axes)
                if t is None:
                    continue
                p, seed, coords = t
                p = csr(p)
                nxt = Level(triple(lev.a, p))
                nxt.coords = coords
                if lev.axes is not None:
                    nxt.axes = self._down_axes(lev,seed,coords)
                yield .77, Link(lev,p,seed), nxt
        for g, nc in self.coarse_points(lev, self.rng):
            for style, cap, alpha in [("keep", 2, .62), ("ua", 1, 0.), ("root", 2, .78)]:
                p, seed = prolong(lev, g, nc, style, cap, alpha, 1)
                yield (0.72 if style != "ua" else 1.0), Link(lev,p,seed), Level(triple(lev.a,p))

    def _cached_templates(self, lev):
        if lev not in self.transfer_cache:
            self.transfer_cache[lev] = ([], self._extension_templates(lev))
        stored, factory = self.transfer_cache[lev]
        yield from stored
        for x in factory:
            stored.append(x)
            yield x

    def _small_templates(self, lev):
        if lev in self.small_cache:
            return self.small_cache[lev]
        choices = []
        self.small_cache[lev] = choices
        for g, nc in itertools.islice(self.coarse_points(lev, self.rng), 3):
            if nc > self.max_n:
                low = Level(triple(lev.a, indicator(g, nc)))
                h, nh = aggregate(low, 2, "mix", self.rng, True)
                g, nc = h[g], nh
            if nc > self.max_n:
                continue
            for style, cap, alp in [("ua", 1, 0.), ("keep", 2, .7)]:
                p, seed = prolong(lev, g, nc, style, cap, alp, 1, 2 if cap > 1 else 0)
                try:
                    choices.append(Hierarchy([Link(lev, p, seed)], Level(triple(lev.a, p)), (Cfg(),)))
                except (ValueError, la.LinAlgError):
                    continue
        return choices

    def _tail(self, lev, budget):
        links, configs = [], []
        while lev.n > self.max_n:
            if budget <= 3 * lev.a.nnz + 2 * lev.n:
                return None
            if lev.n <= 320:
                break
            valid = []
            for at, (weight, lk, nxt) in enumerate(self._cached_templates(lev)):
                left = budget - lk.work(Cfg())
                goal = nxt.n**2 if nxt.n <= self.max_n else 3*nxt.a.nnz + 2*nxt.n
                if left >= goal:
                    opts = (nxt.n+.35*nxt.a.nnz)/(lev.n+.35*lev.a.nnz)
                    valid.append((weight*opts, lk, nxt, left))
                if at >= 2 and len(valid) >= 3 and valid[-1][0] < .36:
                    break
            if not valid:
                return None
            # Penalize needlessly aggressive coarsening. Seek the largest useful
            # interpolation that still leaves a realistic work envelope.
            def tailkey(z):
                score, lk, nxt, left = z
                return (abs(score-.35) + .15 * (left < 5*nxt.a.nnz) +
                        .12*(lk.p.nnz == lev.n) - .12*(nxt.coords is not None))
            _, lk, nxt, budget = min(valid, key=tailkey)
            links.append(lk)
            configs.append(Cfg())
            lev = nxt
            if len(links) >= 8:
                return None
        if lev.n <= self.max_n:
            if lev.n**2 > budget:
                return None
            try:
                return Hierarchy(links, lev, tuple(configs))
            except la.LinAlgError:
                return None

        # Test a dense bottom with an optimal coarse space for the local
        # smoother, alongside a sparse ordinary coarsening.
        candidates = [x for x in self._small_templates(lev) if x.work() <= budget]
        # Dense eigenspaces are used only where the setup and Galerkin fill
        # are both modest.
        spec = []
        for nu, om in [(1, 1.13), (2, 1.13), (3, 1.13), (1, 1.32)]:
            work = budget - (2*nu+1)*lev.a.nnz
            if work < 0:
                continue
            rank = min(self.max_n, lev.n-1, int(max(0., np.sqrt(max(0., lev.n**2+work)) - lev.n)))
            if rank >= 1:
                spec.append((nu, om, rank))
            # A slightly wider orthonormal spectral space can still be used by
            # one further legal level, whose Galerkin matrix is close to I.
            rank2 = min(72, lev.n-1, int(max(0., (np.sqrt(max(0., (lev.n+1)**2+
                                                              3*(work-1))) - lev.n-1)/3)))
            if rank2 > self.max_n:
                spec.append((nu, om, rank2))
        if not hasattr(lev, "basis"):
            lev.basis = {}
        for nu, om, rank in spec:
            if time.monotonic() > self.stop:
                break
            cfg = Cfg(nu=nu, omega=om)
            try:
                if cfg not in lev.basis:
                    lev.basis[cfg] = dense_modes(lev, cfg)
                p = csr(lev.basis[cfg][:, :rank])
                lv2 = Level(triple(lev.a, p))
                li = Link(lev, p)
                if rank > self.max_n:
                    pp = indicator(np.zeros(rank, dtype=np.int32), 1)
                    h = Hierarchy([li, Link(lv2, pp)], Level(triple(lv2.a, pp)),
                                  (cfg, Cfg(omega=1.)))
                else:
                    h = Hierarchy([li], lv2, (cfg,))
                if h.work() <= budget:
                    candidates.append(h)
            except (la.LinAlgError, ValueError):
                pass
        if not candidates:
            return None
        best = min(candidates, key=lambda h: h.estimate(self.probe(lev), 11)[0])
        return Hierarchy(links + best.links, best.last, tuple(configs) + best.configs)

    @staticmethod
    def _down_axes(lev,seed,coords):
        arr = []
        for axis, x in enumerate(lev.axes):
            ind = coords[:,axis]
            if np.max(ind) == 0:
                return None
            v = np.zeros(np.max(ind)+1)
            v[ind] = x[lev.coords[seed,axis]]
            if not np.all(np.diff(v) > 0.):
                return None
            arr.append(v)
        return arr

    def lattice_variants(self):
        lev = self.fine
        coord = recover(lev.a)
        if coord is None:
            return
        lev.coords = coord
        dim = coord.shape[1]
        phys = axis_positions(coord,lev.rows,lev.cols,lev.w) if dim==2 else None
        sched = [((2,)*dim, (0,)*dim, "simplex", 0, False),
                 ((2,)*dim, (1,)*dim, "linear", 0, False),
                 ((3,)*dim, (0,)*dim, "simplex", 3, False),
                 ((2,)*dim, (0,)*dim, "simplex", 4, False),
                 ((2,)*dim, (1,)*dim, "simplex", 0, False)]
        if dim == 2:
            sched += [((3,2), (1,1), "simplex", 3, False), ((2,3), (1,1), "simplex", 3, False),
                      ((2,2), (0,0), "linear", 3, False)]
        if np.quantile(lev.d, .9) > 32.*np.quantile(lev.d, .15):
            sched = [x for x in sched if x[3]]
        if phys is not None:
            lev.axes = phys
            extra = [((2,2),(0,0),"simplex",3,True),((3,1),(1,0),"simplex",3,True),
                     ((1,3),(0,1),"simplex",3,True),((2,2),(1,1),"linear",0,True),
                     ((3,2),(0,1),"simplex",3,True),((2,3),(1,0),"simplex",3,True)]
            sched = [extra[0],sched[0]] + extra[1:]+sched[1:]
        for ix, (step, off, style, relax, weighted) in enumerate(sched):
            if time.monotonic() > self.stop - 3.8:
                return
            t = transfer(coord, step, off, style, phys if weighted else None)
            if t is None:
                continue
            p, seed, coords = t
            p = csr(p)
            if relax:
                LIB.energy(lev.n, len(seed), lev.a.indptr, lev.a.indices,
                           lev.a.data, lev.inv, lev.rcm, p.indptr, p.indices,
                           p.data, np.ones(lev.n), relax, 1.)
                p = normalize(truncate(p, 5 if dim == 3 else 4, 2.e-4), np.ones(lev.n))
            nxt = Level(triple(lev.a, p))
            nxt.coords = coords
            if weighted:
                nxt.axes = self._down_axes(lev,seed,coords)
            yield f"lattice/{step}/{off}/{style}/{relax}/{weighted}", Link(lev, p, seed), nxt
            if ix in (0,2) and phys is not None and time.monotonic() < self.stop-5.:
                tt = semi_template(coord,lev.rows,lev.cols,lev.w,phys,4+ix//2,5.+ix)
                if tt is None:
                    continue
                t, seed = tt
                try:
                    v,loc,_,_ = smooth_samples(lev.a,lev.d,self.rng,56)
                except (RuntimeError,ValueError,la.LinAlgError):
                    continue
                test = np.column_stack((v,.48*loc))
                p = csr(fit_rows(t,test,test[seed],np.ones(lev.n),3,.15,.05))
                yield f"lattice-semi/{ix}", Link(lev,p,seed), Level(triple(lev.a,p))

    def spectral_variants(self):
        if time.monotonic() > self.stop - 3:
            return
        lev = self.fine
        try:
            v, local, ev, positive = smooth_samples(lev.a, lev.d, self.rng, 64)
        except (RuntimeError, ValueError, la.LinAlgError):
            return
        h = max(float(ev[-1]), 1.e-12)
        e = np.maximum(ev, .035*h) / h
        p2 = np.ascontiguousarray(np.column_stack((v * e**(-.21), .65*local)))
        p1 = np.ascontiguousarray(v[:, :48] * (e[:48]**(-.25)))
        p0 = np.ascontiguousarray(v[:, :32] * (e[:32]**(-.35)))
        grouped = {}
        args = [
            (3, .32, 3, 2, .11, .05, 0, 4, "spec"),
            (3, .22, 3, 3, .17, 0., 0, 4, "spec"),
            (3, .32, 3, 2, .065, .16, 1, 4, "spec"),
            (3, .32, 3, 2, .065, .10, 2, 5, "spec"),
            (3, .22, 3, 3, .10, .12, 1, 5, "spec"),
            (4, .22, 3, 3, .13, .08, 0, 5, "spec"),
            (2, .35, 3, 2, .07, .06, 1, 3, "spec"),
            (3, .26, 3, 2, .18, 0., 0, 4, "lloyd"),
            (4, .30, 3, 2, .21, .00, 1, 4, "lloyd"),
            (4, .30, 3, 1, .45, .00, 1, 4, "lloyd"),
            (3, .56, 3, 3, .20, .13, 1, 4, "spec"),
            (3, .32, 3, 1, .11, .00, 0, 4, "spec"),
            (2, .33, 2, 3, .065, .06, 1, 4, "ordinary"),
            (3, .33, 3, 3, .09, .10, 2, 5, "ordinary"),
        ]
        if np.max(lev.deg) > 3.5*np.median(lev.deg):
            args = args[7:10] + args[:7] + args[10:]
        for passes, strength, size_cap, k, penalty, extra, flavor, nstep, typ in args:
            if time.monotonic() > self.stop-1.8:
                return
            key = passes, strength, size_cap, typ
            g, nc = grouped.get(key, (None, None))
            if g is None:
                if typ == "ordinary":
                    g, nc = aggregate(lev, passes, "mix", self.rng, True)
                else:
                    g, nc = spectral_aggregate(lev, passes, p1, size_cap, strength)
                    if typ == "lloyd":
                        g0 = embedded_groups(p0, lev.d, g, nc, .36, 5)
                        _, g = np.unique(g0, return_inverse=True)
                        g, nc = arr_i(g), int(g.max())+1
                grouped[key] = g, nc
            if nc >= lev.n or nc <= 2:
                continue
            temp, seed = prolong(lev, g, nc, "root", 5, .85, nstep)
            panel = p2 if flavor == 0 else p1
            target = np.ones(lev.n)
            if flavor == 2:
                target = positive
                panel = panel / target[:, None]
            p = csr(fit_rows(temp, panel, panel[seed], target, k, penalty, extra))
            if not np.all(np.isfinite(p.data)):
                continue
            yield (f"fit:{typ}/{passes}/{k}/{penalty}/{flavor}/{strength}", Link(lev, p, seed),
                   Level(triple(lev.a, p)))

    def harmonic_variants(self):
        lev = self.fine
        if time.monotonic() > self.stop - 4:
            return
        try:
            v, loc, ev, positive = smooth_samples(lev.a, lev.d, self.rng, 76)
        except (RuntimeError, ValueError, la.LinAlgError):
            return
        e = np.maximum(ev, ev[-1]*.020) / max(float(ev[-1]), 1.e-22)
        v = v * np.maximum(e, 1.e-22)**(-.20)
        emb = p1 = np.ascontiguousarray(v[:, :48])
        p2 = np.ascontiguousarray(np.column_stack((v, .48*loc)))
        big_degree = np.max(lev.deg) > 3.*max(np.median(lev.deg), 1.)
        contrast = np.quantile(lev.d, .9) > 8.*np.quantile(lev.d, .2)
        schedule = [(3, .32, 3, False), (4, .24, 3, False), (3, .38, 2, False)]
        if big_degree:
            schedule = [(3, .22, 3, True), (4, .23, 3, True), (4, .32, 2, False)] + schedule[:2]
        elif contrast:
            schedule.insert(1, (3, .48, 3, True))
        for ip, (passes, strength, size, refine) in enumerate(schedule):
            if time.monotonic() > self.stop - 3:
                return
            g, nc = spectral_aggregate(lev, passes, emb, size, strength)
            if refine:
                g = embedded_groups(emb[:, :36], lev.d, g, nc, .33, 5)
                _, g = np.unique(g, return_inverse=True)
                g, nc = arr_i(g), int(g.max())+1
            if not (7 < nc < lev.n):
                continue
            if big_degree or contrast:
                if ip in (1, 2, 3):
                    pp = csr(local_basis(g, p1, lev.d, .75, .16 if ip == 2 else .128))
                    yield f"local/{ip}", Link(lev, pp), Level(triple(lev.a, pp))
                    base_nnz = pp.nnz
                    # A single light smoothing of these local bases can tame
                    # the most expensive aggregate boundaries.
                    zh = csr(pp - sp.diags(.27*lev.inv, format="csr") @ (lev.a @ pp))
                    zp = truncate(zh, 3, .035)
                    if zp.nnz > base_nnz * .90:
                        yield f"local-smooth/{ip}", Link(lev, zp), Level(triple(lev.a, zp))
            seed = anchors(lev, g, nc)
            try:
                t = ideal_template(lev.a, seed, 6)
            except (RuntimeError, ValueError, la.LinAlgError):
                continue
            if t is None or np.min(np.diff(t.indptr)) < 1:
                continue
            t = normalize(t, np.ones(lev.n))
            for k, fit, penalty, extra, scaled, posts in [
                    (2, False, 0., 0., False, 0), (2, True, .09, .07, False, 0),
                    (3, True, .12, .13, True, 0), (3, False, 0., 0., False, 0),
                    (2, True, .05, .16, False, 2)]:
                if time.monotonic() > self.stop - 2:
                    return
                target = positive if scaled else np.ones(lev.n)
                if fit:
                    v0 = p2 if k == 3 else p1
                    if posts:
                        flag = np.zeros(lev.n, dtype=bool)
                        flag[seed] = True
                        rc = lev.rcm
                        order = np.r_[rc[flag[rc]], rc[~flag[rc]]]
                        projected = smooth_panel(lev, p2, order, 1.10, posts)
                        v0 = np.column_stack((.40*p1, projected))
                    f = v0 / target[:, None]
                    p = csr(fit_rows(t, f, f[seed], target, k, penalty, extra))
                else:
                    p = normalize(truncate(t, k, .045), target)
                yield (f"harmonic/{ip}/{k}/{int(fit)}/{posts}", Link(lev, p, seed),
                       Level(triple(lev.a, p)))

    def mass_variants(self):
        lev = self.fine
        if time.monotonic() > self.stop - 4:
            return
        try:
            v, loc, ev, _ = smooth_samples(lev.a, lev.d, self.rng, 58)
        except (RuntimeError, ValueError, la.LinAlgError):
            return
        ratio = np.maximum(ev, .03*ev[-1])/max(ev[-1], 1.e-22)
        v *= np.maximum(ratio, 1.e-22)**(-.15)
        vp = np.ascontiguousarray(np.column_stack((v, .66*loc)))
        schedule = [(2, .034, 3, .83, 2, False),
                    (2, .009, 3, .65, 2, True),
                    (3, .020, 3, .70, 2, True),
                    (3, .012, 3, .61, 3, True),
                    (2, .025, 3, .72, 1, True),
                    (3, .019, 3, .92, 1, False),
                    (3, .010, 3, .82, 2, False),
                    (2, .015, 2, .59, 2, True)]
        for passes, th, cap, mix, width, affinity in schedule:
            if time.monotonic() > self.stop-3.2:
                return
            g, nc = mass_aggregate(lev, passes, th, cap, mix, v[:, :32] if affinity else None)
            if nc > .80*lev.n or nc < 3:
                continue
            temp, seed = prolong(lev, g, nc, "root", 4, .82, 4)
            flags = np.zeros(lev.n, dtype=bool)
            flags[seed] = True
            rc = lev.rcm
            order = np.r_[rc[flags[rc]], rc[~flags[rc]]]
            gs = smooth_panel(lev, vp, order, 1., 1)
            panel = np.column_stack((.65*v, gs))
            pp = csr(fit_rows(temp, panel, panel[seed], np.ones(lev.n), width, .14, .07))
            yield f"mass/{passes}/{th}/{mix}/{width}", Link(lev, pp, seed), Level(triple(lev.a, pp))

    def line_variants(self):
        lev = self.fine
        top = lev.mx/lev.d
        if np.quantile(top,.65) < .34:
            return
        paths = {}
        panels = None
        for mode, th, stride, exp, phase, ends, adapt in [
            ("mix", .18, 4, 1.0, 0, False, 0), ("mix", .18, 5, .70, 1, True, 1),
            ("max", .28, 5, 1.0, 0, False, 1), ("mix", .13, 5, .70, 0, False, 2),
            ("mass", .09, 6, 1., 0, False, 1), ("mix", .18, 3, .85, 1, False, 0),
            ("mix", .18, 4, 1., 0, False, 2), ("max", .28, 6, .65, 0, False, 2),
            ("mix", .13, 6, .85, 1, True, 1),
        ]:
            if time.monotonic() > self.stop - 3.4:
                break
            key = mode, th
            if key not in paths:
                paths[key] = path_cover(lev.rows, lev.cols, lev.w, lev.d, lev.mx, mode, th)
            chains = paths[key]
            p, seed = line_transfer(chains, lev.n, stride, exp, phase, ends)
            if len(seed) > .70*lev.n or len(seed) <= 2:
                continue
            p = csr(p)
            if adapt == 1:
                a = lev.a
                LIB.energy(lev.n, len(seed), a.indptr, a.indices, a.data, lev.inv, lev.rcm,
                           p.indptr,p.indices,p.data,np.ones(lev.n),5,1.)
                p = normalize(truncate(p,2,3.e-4), np.ones(lev.n))
            if adapt == 2:
                if panels is None:
                    try:
                        v, loc, _, _ = smooth_samples(lev.a, lev.d, self.rng, 60)
                        panels = np.column_stack((v, .50*loc))
                    except (RuntimeError, ValueError, la.LinAlgError):
                        continue
                # Let the sparse fit choose among the path endpoints and
                # alternatives one graph edge away, without moving the anchors.
                unseed = np.ones(lev.n)
                unseed[seed] = 0.
                a = lev.a
                tran = sp.csr_matrix((lev.w*lev.inv[lev.rows]*unseed[lev.rows],
                                      lev.cols.copy(), a.indptr.copy()),shape=a.shape)
                t = normalize(truncate(.62*p + .86*(tran @ p), 5, 1.e-4), np.ones(lev.n))
                p = csr(fit_rows(t, panels, panels[seed], np.ones(lev.n), 3, .12, .06))
            link = Link(lev,p,seed)
            link.line_rank = line_order(chains, lev.rcm, lev.d)
            yield f"line/{mode}/{th}/{stride}/{adapt}", link, Level(triple(lev.a,p))

    def contrast_variants(self):
        lev = self.fine
        vals = np.sort(lev.w[lev.w > 0.])
        if len(vals) < 100:
            return
        gap = np.log(vals[1:]) - np.log(vals[:-1])
        head = len(vals)//10
        last = len(vals)-max(16,len(vals)//250)
        j = head + int(np.argmax(gap[head:last]))
        if gap[j] < math.log(90.):
            return
        hi = lev.w >= vals[j+1]
        strong = csr(sp.csr_matrix((lev.w*hi, lev.cols.copy(), lev.a.indptr.copy()),
                                   shape=lev.a.shape))
        _, g0 = connected_components(strong, directed=False)
        in_high = np.asarray(strong.sum(axis=1)).ravel() > 0.
        if np.mean(in_high) >= .85 or np.count_nonzero(in_high) < 8:
            return
        block = np.where(in_high,g0+1,0)
        mask = (block[lev.rows] == block[lev.cols])
        separated = Level(csr(sp.csr_matrix((lev.a.data*mask, lev.cols.copy(),
                                              lev.a.indptr.copy()), shape=lev.a.shape)))
        target = np.ones(lev.n)
        setup = []
        for passes, mode in [(3, "diag"), (2, "max"), (3, "mix"), (4, "mix")]:
            g,nc = aggregate(separated, passes, mode, self.rng, True)
            if nc < lev.n:
                setup.append(anchors(separated,g,nc))
        if lev.coords is not None:
            dm = lev.coords.shape[1]
            for off in (0,1):
                t = transfer(lev.coords, (2,)*dm, (off,)*dm, "simplex")
                if t is None:
                    continue
                _, gseed, _ = t
                covered = np.unique(block[gseed])
                missing = np.flatnonzero(~np.isin(block, covered))
                if missing.size:
                    unique, ix = np.unique(block[missing],return_index=True)
                    gseed = arr_i(np.r_[gseed, missing[ix]])
                setup.insert(off, gseed)
        panel = None
        for i, seed in enumerate(setup):
            if time.monotonic() > self.stop - 3.5:
                return
            try:
                p0 = ideal_template(lev.a, seed, 7)
            except (RuntimeError,ValueError,la.LinAlgError):
                continue
            if p0 is None or np.min(np.diff(p0.indptr)) < 1:
                continue
            p0 = normalize(p0,target)
            for k in (2,3):
                p = normalize(truncate(p0,k,.030),target)
                yield f"islands/{i}/{k}", Link(lev,p,seed), Level(triple(lev.a,p))
            if panel is None:
                try:
                    v,loc,ev,_ = smooth_samples(lev.a,lev.d,self.rng,64)
                except (RuntimeError,ValueError,la.LinAlgError):
                    break
                # Very small island modes are represented alongside local
                # modes that live mainly in the lower-conductivity region.
                panel = np.column_stack((v, .50*loc))
            for k,reg in [(2,.15),(3,.14)]:
                p = csr(fit_rows(p0,panel,panel[seed],target,k,reg,.05))
                yield f"islands-fit/{i}/{k}", Link(lev,p,seed), Level(triple(lev.a,p))

    def compatible_variants(self):
        lev = self.fine
        hard = np.max(lev.deg) > 3.5*np.median(lev.deg) or np.quantile(lev.d,.88) > 35*np.quantile(lev.d,.18)
        if not hard or time.monotonic() > self.stop - 6:
            return
        try:
            v, loc, e, _ = smooth_samples(lev.a,lev.d,self.rng,72)
        except (RuntimeError,ValueError,la.LinAlgError):
            return
        scale = np.maximum(e,e[-1]*.033)/max(e[-1],1.e-40)
        v *= np.maximum(scale, 1.e-30)**(-.21)
        test = np.column_stack((v, .58*loc))
        target = np.ones(lev.n)
        variants = [(4,.24,3,.132,2), (4,.33,3,.175,2), (3,.24,3,.190,3)]
        for i, (passes, strength, cap, fraction, width) in enumerate(variants):
            if time.monotonic() > self.stop - 3.7:
                break
            g,nc = spectral_aggregate(lev,passes,v[:, :45],cap,strength)
            if not (3 < nc < .25*lev.n):
                continue
            seed = anchors(lev,g,nc)
            try:
                seed = improve_seeds(lev.a,lev.d,seed,self.rng,
                                     int(fraction*lev.n))
                t = ideal_template(lev.a,seed,6)
            except (RuntimeError,ValueError,la.LinAlgError):
                continue
            if t is None or np.min(np.diff(t.indptr)) < 1:
                continue
            t = normalize(t,target)
            order = np.r_[seed,lev.rcm[~np.isin(lev.rcm,seed)]]
            panel = smooth_panel(lev,test,order,1.,2)
            panel = np.column_stack((.44*v,panel))
            for penalty in (.11,.23):
                p = csr(fit_rows(t,panel,panel[seed],target,width,penalty,.08))
                yield f"compatible/{i}/{width}/{penalty}", Link(lev,p,seed), Level(triple(lev.a,p))

    def root_variants(self):
        variants = [
            (3, "mix", True, "keep", 2, .74, 2, 4),
            (3, "mix", True, "root", 2, .82, 3, 5),
            (3, "aff", True, "keep", 2, .68, 2, 3),
            (3, "aff", True, "root", 3, .83, 2, 5),
            (3, "mix", True, "ua", 1, 0., 0, 0),
            (3, "raw", True, "keep", 2, .70, 2, 3),
            (3, "raw", True, "ua", 1, 0., 0, 0),
            (3, "max", True, "root", 2, .82, 4, 7),
            (2, "mix", True, "keep", 2, .68, 1, 2),
            (2, "aff", True, "keep", 3, .73, 1, 4),
            (2, "raw", True, "root", 3, .84, 3, 5),
            (2, "max", False, "root", 2, .82, 2, 4),
            (2, "mix", False, "root", 2, .84, 3, 6),
            (4, "mix", True, "keep", 3, .77, 2, 5),
            (4, "raw", True, "root", 3, .83, 4, 8),
            (4, "raw", True, "ua", 1, 0., 0, 0),
            (4, "aff", True, "keep", 2, .75, 3, 6),
            (4, "max", True, "root", 3, .83, 5, 8),
            (3, "diag", True, "keep", 3, .73, 2, 5),
            (3, "mix", False, "keep", 3, .76, 2, 5),
            (3, "diag", False, "root", 3, .8, 4, 8),
            (2, "mix", True, "ua", 1, 0., 0, 0),
            (3, "max", True, "keep", 4, .75, 3, 8),
            (4, "mix", True, "free", 4, .78, 3, 8),
            (4, "aff", True, "keep", 4, .74, 3, 7),
            (3, "aff", True, "keep", 3, .68, 1, 0),
            (3, "mix", True, "root", 3, .80, 5, 10),
            (3, "mix", True, "keep", 2, .70, 2, -4),
            (5, "mix", True, "root", 4, .82, 5, 9),
        ]
        seen = {}
        for passes, mode, attach, method, cap, alpha, ns, no in variants:
            if time.monotonic() > self.stop:
                break
            key = passes, mode, attach
            if key not in seen:
                seen[key] = aggregate(self.fine, passes, mode, self.rng, attach)
            g, nc = seen[key]
            if nc >= self.fine.n or nc <= 0:
                continue
            p, seed = prolong(self.fine, g, nc, method, cap, alpha, ns, no)
            yield f"{passes}{mode}:{method}{cap}/{ns}/{no}", Link(self.fine, p, seed), Level(triple(self.fine.a,p))

    def init(self):
        a0 = self.fine.a
        lean = self.budget < 10*a0.nnz
        ordinary = self.root_variants()
        head = list(itertools.islice(ordinary, 8))
        alternate = self.spectral_variants()
        third = self.harmonic_variants()
        fourth = self.mass_variants()
        geometry = self.lattice_variants()
        lines = self.line_variants()
        islands = self.contrast_variants()
        compatible = self.compatible_variants()
        hav = list(itertools.islice(alternate, 2))
        streams = (itertools.chain(head[3:], ordinary), compatible, fourth, alternate, third,
                   lines, islands, geometry)
        variants = itertools.chain(head[:3], hav, (x for pair in itertools.zip_longest(
            *streams) for x in reversed(pair) if x is not None))
        for name, link, coarse in variants:
            if time.monotonic() > self.stop - 3.0:
                break
            self.tail_cache.clear()
            self.transfer_cache.clear()
            self.small_cache.clear()
            for nuf, gamma in ([(1,1), (2,1), (1,2)] if lean else
                               [(3,1), (2,1), (2,2), (4,1), (3,2)]):
                if time.monotonic() > self.stop - 2.7:
                    break
                budget = (self.budget - link.work(Cfg(nu=nuf))) // gamma
                if budget <= 0:
                    continue
                try:
                    h = self.tail(coarse, budget)
                    if h is None:
                        continue
                    osmo = [(SSA, "rcm", 1.18), (SSA, "cf", 1.0 if nuf==1 else 1.14)]
                    if name.startswith("lattice"):
                        osmo[1] = (SSA, "lex", 1.16)
                    elif name.startswith("line"):
                        osmo[1] = (SSA, "line", 1.16 if nuf == 1 else 1.34)
                    for kind, order, om in osmo:
                        hi = Hierarchy([link]+h.links, h.last,
                                       (Cfg(nuf,gamma,om,order,kind),)+h.configs)
                        self.push(hi, name, 14)
                except (la.LinAlgError, ValueError, FloatingPointError):
                    continue

    def tune(self):
        self.pool.sort(key=lambda x: x[0])
        frontier, seen = [], set()
        for s, h, name in self.pool:
            key = name, h.configs[0].nu, h.configs[0].gamma
            if key in seen:
                continue
            seen.add(key)
            frontier.append((s, h, name))
            if len(frontier) >= 9:
                break
        for s, h, name in frontier:
            if time.monotonic() > self.stop - 1.65:
                break
            cur = list(h.configs)
            for l in range(len(cur)):
                if time.monotonic() > self.stop - 1.65:
                    break
                q = cur[l]
                lev = h.links[l].level
                rest = h.last.n**2
                for j in range(len(cur)-1, l, -1):
                    rest = h.links[j].work(cur[j]) + cur[j].gamma*rest
                left = self.budget
                for k in range(l):
                    left = (left - h.links[k].work(cur[k])) // cur[k].gamma
                options = [(q.nu, q.gamma), (q.nu+1, q.gamma),
                           (max(1,q.nu-1), q.gamma), (q.nu, 3-q.gamma)]
                current = Hierarchy(h.links, h.last, tuple(cur))
                val = self.push(current, name+"/tune", 19)
                for nu, g in dict.fromkeys(options):
                    if h.links[l].work(Cfg(nu)) + g*rest > left:
                        continue
                    orders = [("rcm", (1.0, 1.22, 1.42, 1.59)), ("cf", (.98, 1.20)),
                              ("srcm", (1.06, 1.30, 1.48)), ("rev", (1.12,1.38))]
                    if l == 0:
                        orders.extend([("scf", (1.04, 1.32)), ("srev", (1.2, 1.46))])
                        if .30 < np.median(lev.mx/lev.d):
                            orders.extend([("balance", (1.21, 1.52)),
                                           ("balance2", (1.35, 1.60))])
                    if lev.coords is not None:
                        orders.extend([("lex", (1.15, 1.40)), ("lex2", (1.22,))])
                    if hasattr(h.links[l], "line_rank"):
                        orders.extend([("line", (1., 1.38, 1.62)), ("lrev", (1.36, 1.55)),
                                       ("lcf", (1.,))])
                    for order, oms in orders:
                        if time.monotonic() > self.stop - 1.65:
                            break
                        for om in oms:
                            cfg = Cfg(nu, g, om, order)
                            cs = cur[:]
                            cs[l] = cfg
                            nh = Hierarchy(h.links, h.last, tuple(cs))
                            v = self.push(nh, name+"/tune", 19)
                            if v < val:
                                val, current = v, nh
                    if nu >= 2:
                        hi = float(np.max(np.asarray(abs(lev.a).sum(axis=1)).ravel()*lev.inv))
                        for lo in (.10, .24, .48):
                            cs = cur[:]
                            cs[l] = Cfg(nu, g, kind=CHEB, lo=min(lo,hi*.35),hi=hi*1.0001)
                            nh = Hierarchy(h.links, h.last, tuple(cs))
                            v = self.push(nh, name+"/tune", 19)
                            if v < val:
                                val, current = v, nh
                cur = list(current.configs)

    def _replace_first(self, h, p):
        original = h.links[0]
        link = Link(self.fine,p,original.seeds)
        if hasattr(original, "line_rank"):
            link.line_rank = original.line_rank
        links = [link]
        lev = Level(triple(self.fine.a,p))
        for further in h.links[1:]:
            lev.coords = further.level.coords
            lev.axes = further.level.axes
            q = Link(lev,further.p,further.seeds)
            if hasattr(further, "line_rank"):
                q.line_rank = further.line_rank
            links.append(q)
            lev = Level(triple(lev.a,q.p))
        return Hierarchy(links,lev,h.configs)

    def refine(self):
        deadline = min(self.stop,time.monotonic()+2.2)
        shortlist = sorted(self.pool,key=lambda t:t[0])
        observed = set()
        for _, h, name in shortlist:
            if time.monotonic() > deadline - .30 or len(observed) >= 4:
                break
            original = h.links[0]
            p = original.p
            if id(p) in observed or np.max(np.diff(p.indptr)) > 5:
                continue
            mass = np.asarray(p.sum(axis=1)).ravel()
            if np.min(mass) < .10 or np.max(mass) > 2.5 or p.nnz < 1.15*len(mass):
                continue
            observed.add(id(p))
            a = self.fine.a
            ac = h.links[1].level.a if len(h.links)>1 else h.last.a
            try:
                lc = splu(ac.tocsc(),permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
                          options={"SymmetricMode":True})
                e, v = h.estimate_reference(self.probe(self.fine),39, modes=8)
                d = np.sqrt(np.sum(self.fine.d[:,None]*v*v,axis=0))
                v /= np.maximum(d, 1.e-40)
                v *= (np.maximum(e/max(e[0],1.e-10),1.0))**(-.38)
                cfg = h.configs[0]
                parameter, perm = original.params(cfg)
                if cfg.kind == SSA:
                    sv = smooth_panel(self.fine,v,perm,cfg.omega,cfg.nu)
                else:
                    sv = v.copy()
                    for row in parameter:
                        sv -= row[:,None]*(a@sv)
                vc = lc.solve(original.pt @ (a@sv))
                p0 = normalize(csr(abs(p)),np.ones(len(mass)))
                for penalty, mix in ((.24,.55),(.10,.35),(.40,.72)):
                    if time.monotonic() > deadline:
                        break
                    # Solve the local fits using unit row sums after scaling
                    # the target samples by the existing partition.
                    ph = csr(fit_rows(p0,sv/mass[:,None],vc,mass,3,penalty,.18))
                    p1 = csr((1.-mix)*p+mix*ph)
                    trial = self._replace_first(h,p1)
                    self.push(trial,name+"/refit",26)
            except (RuntimeError,la.LinAlgError,ValueError,FloatingPointError):
                continue

    def finish(self):
        self.pool.sort(key=lambda x: x[0])
        val, best = math.inf, self.best
        first = self.pool[:12]
        alternatives = []
        seen = {id(h.links[0].p) for _, h, _ in first}
        for item in self.pool[12:]:
            key = id(item[1].links[0].p)
            if key in seen:
                continue
            seen.add(key)
            alternatives.append(item)
            if len(alternatives) == 14:
                break
        for i, (s, h, name) in enumerate(first + alternatives):
            if i >= 3 and time.monotonic() > self.stop + 1.90:
                break
            try:
                ker = h.estimate(self.probe(self.fine), 47, full=True)[0]
                if ker < val and self.validate(h):
                    val, best = ker, h
            except (la.LinAlgError, ValueError):
                pass
        if not math.isfinite(val) and not self.validate(best):
            best = sure_fallback(self.fine, self.max_n)
        return best

    def validate(self, h):
        if not (0 < len(h.links) <= 64 and h.last.n <= self.max_n and h.work() <= self.budget):
            return False
        for l in h.links[1:]:
            lv = l.level
            if not hasattr(lv, "positive"):
                try:
                    if lv.n <= 280:
                        la.cholesky(lv.a.toarray(), lower=True, check_finite=True)
                        lv.positive = True
                    else:
                        f = splu(lv.a.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                                 options={"SymmetricMode":True})
                        lv.positive = bool(np.array_equal(f.perm_r, f.perm_c) and
                                           np.all(f.U.diagonal() > 0.))
                except (ValueError, RuntimeError, la.LinAlgError):
                    lv.positive = False
            if not lv.positive:
                return False
        rng = np.random.default_rng(42590017)
        for _ in range(2):
            u, v = rng.normal(size=(2,self.fine.n))
            zu, zv = h.cycle(u), h.cycle(v)
            a, b = u@zv, v@zu
            if abs(a-b) > 5.e-9*max(1.e-30, abs(a)+abs(b)):
                return False
            if not (np.all(np.isfinite(zu)) and np.all(np.isfinite(zv)) and u@zu > 0. and v@zv > 0.):
                return False
        return True


def save(h, out):
    data, meta = {}, []
    for k, (l, c) in enumerate(zip(h.links, h.configs)):
        for name in ("indptr", "indices", "data"):
            data[f"P_{k}_{name}"] = getattr(l.p, name)
        data[f"P_{k}_shape"] = np.asarray(l.p.shape, dtype=np.int64)
        d = {"smoother": c.kind, "nu": c.nu, "gamma": c.gamma}
        if c.kind == SSA:
            d["omega"] = c.omega
            data[f"perm_{k}"] = l.perm(c.order)
        if c.kind == CHEB:
            d.update(nu=1, degree=c.nu, lmin=c.lo, lmax=c.hi)
        meta.append(d)
    data["num_levels"] = np.int64(len(meta))
    data["meta_json"] = np.array(json.dumps({"levels": meta}, separators=(",", ":")))
    with open(out, "wb") as file:
        np.savez(file, **data)


def main(inp, out):
    with np.load(inp, allow_pickle=False) as z:
        a = csr(sp.csr_matrix((z["A_data"], z["A_indices"], z["A_indptr"]),
                              shape=tuple(z["A_shape"])))
        max_n = int(z["n_coarse_max"])
        budget = int(a.nnz * float(z["gamma_max"]) + 1.e-8)
        lim = float(z["time_limit_s"])
    s = Search(a, max_n, budget, START + min(23.0, lim-6.5))
    s.init()
    s.tune()
    s.refine()
    h = s.finish()
    save(h, out)
    if s.debug:
        print(f"selected work={h.work()/a.nnz:.3f}, setup={time.monotonic()-START:.3f}s",
              file=sys.stderr)


if __name__ == "__main__":
    LIB = load_native()
    main(*sys.argv[1:])
