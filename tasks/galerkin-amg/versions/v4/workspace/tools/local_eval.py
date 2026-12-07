#!/usr/bin/env python3
"""Self-contained local sample evaluator for galerkin-amg v4 (with generalized AMLI cycle).

Runs <submission_dir>/run.sh on the 12 sample .npz files in /workspace/samples/ (or --samples-dir)
and verifies every exact Galerkin constraint, generalized AMLI coarse-grid polynomial, recursive
cycle work budget, per-case wall-clock threshold max(5 s, 1.5 x t_ref), symmetry/positivity,
and A-inner-product Lanczos condition number kappa(Z A) identically to formal grading.

Usage: python3 /workspace/tools/local_eval.py [/workspace/submission] [--ids ID ...] [--samples-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ERROR_CAP = 5.0
MAX_LEVELS = 64
MAX_SWEEPS = 64
MAX_GAMMA = 16


def _canonicalize_csr(A: sp.spmatrix) -> sp.csr_matrix:
    M = sp.csr_matrix(A, dtype=np.float64, copy=True)
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    M.indptr = np.ascontiguousarray(M.indptr, dtype=np.int32)
    M.indices = np.ascontiguousarray(M.indices, dtype=np.int32)
    M.data = np.ascontiguousarray(M.data, dtype=np.float64)
    return M


def _load_input_npz(path: Path) -> tuple[sp.csr_matrix, int, float, float]:
    with np.load(str(path), allow_pickle=False) as z:
        shape = tuple(int(v) for v in np.asarray(z['A_shape'], dtype=np.int64).ravel())
        A = sp.csr_matrix(
            (
                np.asarray(z['A_data'], dtype=np.float64),
                np.asarray(z['A_indices'], dtype=np.int32),
                np.asarray(z['A_indptr'], dtype=np.int32),
            ),
            shape=shape,
        )
        n_coarse_max = int(np.asarray(z['n_coarse_max']).item())
        gamma_max = float(np.asarray(z['gamma_max']).item())
        time_limit_s = float(np.asarray(z['time_limit_s']).item()) if 'time_limit_s' in z.files else 30.0
    return _canonicalize_csr(A), n_coarse_max, gamma_max, time_limit_s


def _default_stationary_poly(gamma: int) -> list[float]:
    if gamma == 1:
        return [1.0]
    if gamma == 2:
        return [2.0, -1.0]
    return [float(((-1) ** (j - 1)) * math.comb(gamma, j)) for j in range(1, gamma + 1)]


def _lower_bound_lmax_dinv_a(A: sp.csr_matrix, n_steps: int = 20) -> float:
    diag = A.diagonal()
    inv_sqrt = 1.0 / np.sqrt(diag)
    n = A.shape[0]
    rng = np.random.default_rng(7777 + n)
    x = rng.standard_normal(n)
    x /= max(float(np.linalg.norm(x)), 1e-30)
    lam = 0.0
    for _ in range(n_steps):
        y = inv_sqrt * (A @ (inv_sqrt * x))
        nrm = float(np.linalg.norm(y))
        if nrm <= 1e-30 or not math.isfinite(nrm):
            return 0.0
        lam = float(np.dot(x, y))
        x = y / nrm
    y = inv_sqrt * (A @ (inv_sqrt * x))
    return max(lam, float(np.dot(x, y)))


@dataclass
class _Smoother:
    kind: str
    nu: int = 1
    omega: float = 1.0
    degree: int = 1
    lmin: float = 0.1
    lmax: float = 2.0
    perm: np.ndarray | None = None

    @property
    def sweeps_eff(self) -> int:
        return int(self.nu) * int(self.degree) if self.kind == 'chebyshev' else int(self.nu)


class _VerifiedAMG:
    def __init__(self, A0: sp.csr_matrix, out_npz: Path, n_coarse_max: int, gamma_max: float):
        with np.load(str(out_npz), allow_pickle=False) as z:
            data_map = {k: z[k] for k in z.files}

        if 'num_levels' not in data_map or 'meta_json' not in data_map:
            raise ValueError('output.npz missing num_levels or meta_json')
        L_raw = np.asarray(data_map['num_levels']).item()
        if isinstance(L_raw, bool) or not isinstance(L_raw, (int, np.integer)):
            raise ValueError(f'num_levels must be integer, got {L_raw!r}')
        L = int(L_raw)
        if L < 0 or L > MAX_LEVELS:
            raise ValueError(f'num_levels={L} outside [0, {MAX_LEVELS}]')

        meta_raw = np.asarray(data_map['meta_json']).item()
        if isinstance(meta_raw, bytes):
            meta_raw = meta_raw.decode('utf-8')
        meta = json.loads(str(meta_raw))
        if not isinstance(meta, dict) or not isinstance(meta.get('levels'), list) or len(meta['levels']) != L:
            raise ValueError('invalid meta_json["levels"]')

        A_cur = _canonicalize_csr(A0)
        self.A_list: list[sp.csr_matrix] = [A_cur]
        self.P_list: list[sp.csr_matrix] = []
        self.PT_list: list[sp.csr_matrix] = []
        self.smoothers: list[_Smoother] = []
        self.gammas: list[int] = []
        self.polys: list[list[float]] = []
        self._cache: list[dict[str, Any]] = []

        for lv in range(L):
            for k in (f'P_{lv}_data', f'P_{lv}_indices', f'P_{lv}_indptr', f'P_{lv}_shape'):
                if k not in data_map:
                    raise ValueError(f'Missing {k}')
            shp = np.asarray(data_map[f'P_{lv}_shape']).ravel()
            if shp.shape != (2,) or not np.issubdtype(shp.dtype, np.integer):
                raise ValueError(f'Level {lv}: invalid P_{lv}_shape')
            n_f, n_c = int(shp[0]), int(shp[1])
            if n_f != A_cur.shape[0] or not (1 <= n_c < n_f):
                raise ValueError(f'Level {lv}: invalid P shape ({n_f}, {n_c}) for n={A_cur.shape[0]}')

            pdata = np.asarray(data_map[f'P_{lv}_data'], dtype=np.float64)
            pidx = np.asarray(data_map[f'P_{lv}_indices'])
            pptr = np.asarray(data_map[f'P_{lv}_indptr'])
            if pdata.ndim != 1 or pidx.ndim != 1 or pptr.ndim != 1:
                raise ValueError(f'Level {lv}: CSR arrays must be 1D')
            if not (np.issubdtype(pidx.dtype, np.integer) and np.issubdtype(pptr.dtype, np.integer)):
                raise ValueError(f'Level {lv}: CSR indices/indptr must be integer')
            if len(pptr) != n_f + 1 or len(pidx) != len(pdata):
                raise ValueError(f'Level {lv}: invalid CSR lengths')
            if int(pptr[0]) != 0 or int(pptr[-1]) != len(pdata) or np.any(np.diff(pptr) < 0):
                raise ValueError(f'Level {lv}: invalid indptr')
            if len(pidx) > 0 and (int(np.min(pidx)) < 0 or int(np.max(pidx)) >= n_c):
                raise ValueError(f'Level {lv}: column indices out of range')
            if not np.all(np.isfinite(pdata)):
                raise ValueError(f'Level {lv}: non-finite entries in P')

            P = _canonicalize_csr(sp.csr_matrix((pdata, pidx.astype(np.int32), pptr.astype(np.int32)), shape=(n_f, n_c)))
            if P.nnz == 0:
                raise ValueError(f'Level {lv}: empty P')

            lm = meta['levels'][lv]
            kind = str(lm.get('smoother', ''))
            g = lm.get('gamma', 1)
            if isinstance(g, bool) or not isinstance(g, int) or not (1 <= g <= MAX_GAMMA):
                raise ValueError(f'Level {lv}: gamma must be int in [1, {MAX_GAMMA}]')

            poly_raw = lm.get('poly', None)
            if poly_raw is None:
                poly_lv = _default_stationary_poly(g)
            else:
                if not isinstance(poly_raw, list) or not (1 <= len(poly_raw) <= g):
                    raise ValueError(f'Level {lv}: poly must be a list of 1..{g} finite floats')
                poly_lv = []
                for c in poly_raw:
                    if isinstance(c, bool) or not isinstance(c, (int, float)):
                        raise ValueError(f'Level {lv}: non-numeric poly coefficient {c!r}')
                    cf = float(c)
                    if not math.isfinite(cf):
                        raise ValueError(f'Level {lv}: non-finite poly coefficient {c!r}')
                    poly_lv.append(cf)

            def _gi(k: str, d: int) -> int:
                v = lm.get(k, d)
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValueError(f'Level {lv}: {k} must be int')
                return int(v)

            if kind == 'l1_jacobi':
                sm = _Smoother('l1_jacobi', nu=_gi('nu', _gi('sweeps', 1)) if ('nu' in lm or 'sweeps' in lm) else 1)
            elif kind == 'jacobi':
                sm = _Smoother('jacobi', nu=_gi('nu', _gi('sweeps', 1)) if ('nu' in lm or 'sweeps' in lm) else 1,
                               omega=float(lm.get('omega', 2.0 / 3.0)))
            elif kind == 'ssor':
                perm = np.asarray(data_map[f'perm_{lv}']) if f'perm_{lv}' in data_map else (
                    np.asarray(lm['perm']) if lm.get('perm') is not None else None
                )
                sm = _Smoother('ssor', nu=_gi('nu', _gi('sweeps', 1)) if ('nu' in lm or 'sweeps' in lm) else 1,
                               omega=float(lm.get('omega', 1.0)), perm=perm)
            elif kind == 'chebyshev':
                if 'degree' in lm:
                    deg, nu = _gi('degree', 1), _gi('nu', 1)
                else:
                    deg, nu = _gi('nu', _gi('sweeps', 1)), 1
                if 'lmin' not in lm or 'lmax' not in lm:
                    raise ValueError(f'Level {lv}: chebyshev requires lmin and lmax')
                sm = _Smoother('chebyshev', nu=nu, degree=deg, lmin=float(lm['lmin']), lmax=float(lm['lmax']))
            else:
                raise ValueError(f'Level {lv}: unknown smoother {kind!r}')

            if not (1 <= sm.sweeps_eff <= MAX_SWEEPS):
                raise ValueError(f'Level {lv}: sweeps_eff={sm.sweeps_eff} out of bounds')

            self._cache.append(self._prep(A_cur, sm, lv))
            PT = _canonicalize_csr(P.T)
            self.P_list.append(P)
            self.PT_list.append(PT)
            self.smoothers.append(sm)
            self.gammas.append(g)
            self.polys.append(poly_lv)

            A_next = _canonicalize_csr(0.5 * ((PT @ A_cur @ P) + (PT @ A_cur @ P).T))
            if not np.all(np.isfinite(A_next.data)) or not np.all(A_next.diagonal() > 0.0):
                raise ValueError(f'Level {lv + 1}: invalid Galerkin matrix')
            self.A_list.append(A_next)
            A_cur = A_next

        n_c_last = self.A_list[-1].shape[0]
        if n_c_last > n_coarse_max:
            raise ValueError(f'Coarsest size {n_c_last} > n_coarse_max={n_coarse_max}')
        try:
            self.L_coarse = np.linalg.cholesky(self.A_list[-1].toarray())
        except np.linalg.LinAlgError as exc:
            raise ValueError('Coarsest matrix A_L is not SPD') from exc

        w = float(n_c_last ** 2)
        for lv in range(L - 1, -1, -1):
            w = (2.0 * self.smoothers[lv].sweeps_eff + 1.0) * float(self.A_list[lv].nnz) + 2.0 * float(self.P_list[lv].nnz) + self.gammas[lv] * w
        self.cycle_complexity = w / float(self.A_list[0].nnz)
        if self.cycle_complexity > gamma_max + 1e-12:
            raise ValueError(f'Cycle complexity {self.cycle_complexity:.4f} > budget {gamma_max}')

    def _prep(self, A: sp.csr_matrix, sm: _Smoother, lv: int) -> dict[str, Any]:
        n = A.shape[0]
        diag = A.diagonal()
        if not np.all(diag > 0.0):
            raise ValueError(f'Level {lv}: non-positive diagonal')
        if sm.kind == 'l1_jacobi':
            return {'inv_d': 1.0 / np.asarray(np.abs(A).sum(axis=1)).ravel()}
        if sm.kind == 'jacobi':
            if not (math.isfinite(sm.omega) and 0.0 < sm.omega < 2.0):
                raise ValueError(f'Level {lv}: bad omega')
            if sm.omega * _lower_bound_lmax_dinv_a(A) >= 2.0 - 1e-12:
                raise ValueError(f'Level {lv}: Jacobi violates SPD bound')
            return {'inv_d': sm.omega / diag}
        if sm.kind == 'ssor':
            if not (math.isfinite(sm.omega) and 0.0 < sm.omega < 2.0):
                raise ValueError(f'Level {lv}: bad omega')
            if sm.perm is not None:
                p = np.asarray(sm.perm)
                if p.ndim != 1 or p.shape[0] != n or not np.issubdtype(p.dtype, np.integer):
                    raise ValueError(f'Level {lv}: bad perm')
                p = p.astype(np.int32)
                if not np.array_equal(np.sort(p), np.arange(n, dtype=np.int32)):
                    raise ValueError(f'Level {lv}: invalid permutation')
                P_ord = sp.csr_matrix((np.ones(n), (np.arange(n, dtype=np.int32), p)), shape=(n, n))
                Ao = _canonicalize_csr(P_ord @ A @ P_ord.T)
            else:
                p, Ao = None, A
            L = (sp.tril(Ao, k=-1, format='csr') + sp.diags(Ao.diagonal() / sm.omega, format='csr')).tocsr()
            L.sort_indices()
            U = L.T.tocsr()
            U.sort_indices()
            return {'L': L, 'U': U, 'perm': p, 'Ao': Ao}
        if sm.kind == 'chebyshev':
            if not (math.isfinite(sm.lmin) and math.isfinite(sm.lmax) and 0.0 < sm.lmin < sm.lmax):
                raise ValueError(f'Level {lv}: bad Chebyshev bounds')
            theta = (2.0 * np.arange(sm.degree, dtype=np.float64) + 1.0) * math.pi / (2.0 * sm.degree)
            roots = 0.5 * (sm.lmax + sm.lmin) + 0.5 * (sm.lmax - sm.lmin) * np.cos(theta)
            lmax_lb = _lower_bound_lmax_dinv_a(A)
            if abs(float(np.prod(1.0 - lmax_lb / roots))) >= 1.0 - 1e-12:
                raise ValueError(f'Level {lv}: Chebyshev unstable at lmax_lb={lmax_lb:.4f}')
            return {'inv_d': 1.0 / diag, 'weights': 1.0 / roots}
        raise ValueError(sm.kind)

    def _pre(self, lv: int, b: np.ndarray) -> np.ndarray:
        A, sm, c = self.A_list[lv], self.smoothers[lv], self._cache[lv]
        if sm.kind in ('l1_jacobi', 'jacobi'):
            x = c['inv_d'] * b
            for _ in range(sm.nu - 1):
                x = x + c['inv_d'] * (b - A @ x)
            return x
        if sm.kind == 'ssor':
            p = c['perm']
            bo, Ao = (b[p], c['Ao']) if p is not None else (b, A)
            xo = spla.spsolve_triangular(c['L'], bo, lower=True)
            for _ in range(sm.nu - 1):
                xo = xo + spla.spsolve_triangular(c['L'], bo - Ao @ xo, lower=True)
            if p is not None:
                out = np.empty_like(b)
                out[p] = xo
                return out
            return xo
        x = np.zeros_like(b)
        first = True
        for _ in range(sm.nu):
            for w in c['weights']:
                x = (w * c['inv_d']) * b if first else x + (w * c['inv_d']) * (b - A @ x)
                first = False
        return x

    def _post(self, lv: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        A, sm, c = self.A_list[lv], self.smoothers[lv], self._cache[lv]
        if sm.kind in ('l1_jacobi', 'jacobi'):
            for _ in range(sm.nu):
                x = x + c['inv_d'] * (b - A @ x)
            return x
        if sm.kind == 'ssor':
            p = c['perm']
            xo, bo, Ao = (x[p].copy(), b[p], c['Ao']) if p is not None else (x.copy(), b, A)
            for _ in range(sm.nu):
                xo = xo + spla.spsolve_triangular(c['U'], bo - Ao @ xo, lower=False)
            if p is not None:
                out = np.empty_like(x)
                out[p] = xo
                return out
            return xo
        for _ in range(sm.nu):
            for w in reversed(c['weights']):
                x = x + (w * c['inv_d']) * (b - A @ x)
        return x

    def _apply_coarse_poly(self, lv: int, rc: np.ndarray) -> np.ndarray:
        coeffs = self.polys[lv]
        d = len(coeffs)
        if d == 1:
            ec = self._cycle(lv + 1, rc)
            return ec if coeffs[0] == 1.0 else coeffs[0] * ec
        if d == 2 and coeffs[0] == 2.0 and coeffs[1] == -1.0:
            ec = self._cycle(lv + 1, rc)
            return ec + self._cycle(lv + 1, rc - self.A_list[lv + 1] @ ec)
        Ac = self.A_list[lv + 1]
        y = self._cycle(lv + 1, coeffs[d - 1] * rc)
        for j in range(d - 2, -1, -1):
            y = self._cycle(lv + 1, coeffs[j] * rc + Ac @ y)
        return y

    def _cycle(self, lv: int, b: np.ndarray) -> np.ndarray:
        if lv == len(self.P_list):
            return np.linalg.solve(self.L_coarse.T, np.linalg.solve(self.L_coarse, b))
        x = self._pre(lv, b)
        rc = self.PT_list[lv] @ (b - self.A_list[lv] @ x)
        ec = self._apply_coarse_poly(lv, rc)
        return self._post(lv, x + self.P_list[lv] @ ec, b)

    def apply(self, b: np.ndarray) -> np.ndarray:
        return self._cycle(0, b)


def _lanczos_kappa(A: sp.csr_matrix, apply_Z, max_iters: int = 200, tol: float = 1e-3, seed: int = 12345) -> float:
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    u1, u2 = rng.standard_normal(n), rng.standard_normal(n)
    z1, z2 = apply_Z(u1), apply_Z(u2)
    if not (np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))):
        raise ValueError('non-finite Z output')
    d12, d21 = float(np.dot(u1, z2)), float(np.dot(u2, z1))
    if abs(d12 - d21) / max(1e-30, abs(d12) + abs(d21)) > 1e-8:
        raise ValueError('Z not symmetric')
    if float(np.dot(u1, z1)) <= 0.0 or float(np.dot(u2, z2)) <= 0.0:
        raise ValueError('Z not positive definite')

    v = rng.standard_normal(n)
    w = A @ v
    nrm = math.sqrt(float(np.dot(v, w)))
    v /= nrm
    w /= nrm
    max_k = min(max_iters, n)
    V = np.zeros((n, max_k + 1))
    W = np.zeros((n, max_k + 1))
    V[:, 0], W[:, 0] = v, w
    alphas = np.zeros(max_k)
    betas = np.zeros(max_k)
    lmin, lmax = 0.0, 0.0
    for j in range(max_k):
        z = apply_Z(W[:, j])
        alpha = float(np.dot(W[:, j], z))
        if alpha <= 0.0 or not math.isfinite(alpha):
            raise ValueError(f'non-positive Rayleigh quotient {alpha:.3e}')
        alphas[j] = alpha
        r = z - alpha * V[:, j]
        if j > 0:
            r -= betas[j - 1] * V[:, j - 1]
        for _ in range(2):
            r -= V[:, :j + 1] @ (W[:, :j + 1].T @ r)
        wr = A @ r
        bsq = float(np.dot(r, wr))
        if bsq <= 1e-28:
            m = j + 1
            ev = np.linalg.eigvalsh(np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1))
            lmin, lmax = float(ev[0]), float(ev[-1])
            break
        beta = math.sqrt(bsq)
        betas[j] = beta
        V[:, j + 1], W[:, j + 1] = r / beta, wr / beta
        if (j + 1) >= 20 and ((j + 1) % 10 == 0 or j == max_k - 1):
            m = j + 1
            ev, evec = np.linalg.eigh(np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1))
            lmin, lmax = float(ev[0]), float(ev[-1])
            if lmin <= 0.0:
                raise ValueError(f'non-positive Ritz value {lmin:.3e}')
            if beta * abs(float(evec[-1, 0])) / lmin < tol and beta * abs(float(evec[-1, -1])) / lmax < tol:
                break
    if lmin <= 0.0 or not (math.isfinite(lmin) and math.isfinite(lmax)):
        raise ValueError('invalid spectrum')
    return lmax / lmin


def eval_one(sub_dir: Path, inst: dict[str, Any], npz_path: Path) -> dict[str, Any]:
    iid = inst['id']
    A, n_coarse_max, gamma_max, time_limit_s = _load_input_npz(npz_path)
    if 'strong_wall_s' in inst and inst['strong_wall_s'] is not None:
        wall_cap = max(5.0, 1.5 * float(inst['strong_wall_s']))
    else:
        wall_cap = time_limit_s
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    with tempfile.TemporaryDirectory() as td:
        out_npz = Path(td) / 'output.npz'
        t0 = time.monotonic()
        try:
            done = subprocess.run(
                ['./run.sh', str(npz_path), str(out_npz)],
                cwd=sub_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=wall_cap,
            )
            solve_s = time.monotonic() - t0
            if done.returncode != 0:
                err = (done.stderr or done.stdout).strip().splitlines()
                raise RuntimeError(f'exit {done.returncode}: {err[-1] if err else "no output"}')
            if not out_npz.is_file():
                raise RuntimeError('output.npz not written')
            amg = _VerifiedAMG(A, out_npz, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
            kap = _lanczos_kappa(A, amg.apply)
            err_val = min(max(math.log10(max(kap, 1.0)), 0.0), ERROR_CAP)
            return {
                'id': iid,
                'family': inst['family'],
                'regime': inst['regime'],
                'ok': True,
                'log10_kappa': err_val,
                'kappa': kap,
                'cycle_complexity': amg.cycle_complexity,
                'solve_s': round(solve_s, 3),
                'reason': None,
            }
        except Exception as exc:
            return {
                'id': iid,
                'family': inst['family'],
                'regime': inst['regime'],
                'ok': False,
                'log10_kappa': ERROR_CAP,
                'kappa': None,
                'cycle_complexity': None,
                'solve_s': round(time.monotonic() - t0, 3),
                'reason': str(exc),
            }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('submission', nargs='?', type=Path, default=Path('/workspace/submission'))
    ap.add_argument('--samples-dir', type=Path, default=Path('/workspace/samples'))
    ap.add_argument('--ids', nargs='*', default=None)
    args = ap.parse_args()

    sub_dir = args.submission.resolve()
    samples_dir = args.samples_dir.resolve()
    meta_file = samples_dir / 'samples.json'
    if not meta_file.is_file():
        meta_file = samples_dir / 'instances.json'
    data = json.loads(meta_file.read_text())
    instances = data['instances']
    if args.ids:
        wanted = set(args.ids)
        instances = [x for x in instances if x['id'] in wanted]

    if (sub_dir / 'build.sh').is_file():
        done = subprocess.run(['bash', 'build.sh'], cwd=sub_dir)
        if done.returncode != 0:
            sys.exit(f'build.sh failed with exit {done.returncode}')

    rows = []
    for inst in instances:
        npz_path = samples_dir / f"{inst['id']}.npz"
        if not npz_path.is_file():
            npz_path = samples_dir / 'npz' / f"{inst['id']}.npz"
        r = eval_one(sub_dir, inst, npz_path)
        rows.append(r)
        st = 'OK' if r['ok'] else f'FAIL({r["reason"]})'
        cyc_s = f"{r['cycle_complexity']:.2f}/{inst['gamma_max']:.1f}" if r['cycle_complexity'] is not None else f"---/{inst['gamma_max']:.1f}"
        ref_s = ''
        if 'weak_log10_kappa' in inst and 'strong_log10_kappa' in inst:
            ref_s = f" (weak={inst['weak_log10_kappa']:.3f}, strong={inst['strong_log10_kappa']:.3f})"
        print(
            f"  {r['id']:22s} {r['family']:19s} {r['regime']:8s} | {st:8s} | "
            f"e={r['log10_kappa']:.3f}{ref_s} | wu={cyc_s} | {r['solve_s']:.2f}s",
            flush=True,
        )

    def _agg(vals_by_row: list[tuple[dict, float]]) -> float:
        by_fr = defaultdict(lambda: defaultdict(list))
        for row, v in vals_by_row:
            by_fr[row['family']][row['regime']].append(v)
        return float(np.mean([np.mean([np.mean(vs) for vs in regs.values()]) for regs in by_fr.values()]))

    E = _agg([(r, r['log10_kappa']) for r in rows])
    n_fail = sum(not r['ok'] for r in rows)
    by_id = {x['id']: x for x in instances}
    if all('weak_log10_kappa' in by_id[r['id']] and 'strong_log10_kappa' in by_id[r['id']] for r in rows):
        U = _agg([(r, float(by_id[r['id']]['weak_log10_kappa'])) for r in rows])
        W = _agg([(r, float(by_id[r['id']]['strong_log10_kappa'])) for r in rows])
        # v4 drops the failure-rate cliff: a failed case already carries the metric maximum
        # into E, and that is the whole penalty.
        if E >= U:
            sc = 0.0
        elif E >= W:
            sc = 50.0 * (U - E) / (U - W)
        else:
            sc = max(0.0, min(100.0, 100.0 - 50.0 * E / W))
        print(f'\nSamples summary: {len(rows) - n_fail}/{len(rows)} OK | E={E:.4f} (weak U={U:.4f}, strong W={W:.4f}) -> {sc:.1f} / 100')
    else:
        print(f'\nSamples summary: {len(rows) - n_fail}/{len(rows)} OK | E={E:.4f}')


if __name__ == '__main__':
    main()
