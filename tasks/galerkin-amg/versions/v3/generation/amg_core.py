"""Core SWCDDM generator, strict Galerkin AMG verifier (with generalized AMLI cycle),
A-inner-product Lanczos evaluator, and scoring for galerkin-amg v3.

CRITICAL SOP RULE:
  NO top-level SciPy import! All `scipy.sparse` imports are deferred inside generator & evaluator
  functions so `aggregate()`, `score_100()`, and `log10_kappa()` import cleanly in `nexus/.venv`
  (which has NumPy but no SciPy).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

ERROR_CAP = 5.0
N_COARSE_MAX = 24
MAX_LEVELS = 64
MAX_SWEEPS = 64
MAX_GAMMA = 16

BUDGET_REGIMES: dict[str, float] = {
    'lean': 7.5,
    'standard': 14.0,
}

FAMILIES: tuple[str, ...] = (
    'aniso_swirl_2d',
    'jump_coeff_3d',
    'spe10_channel_2d',
    'stretched_graded_2d',
    'suitesparse_graph',
    'cutcell_neumann_2d',
)

ASSETS_DIR = Path(__file__).resolve().parent / 'assets'
_SPE10_CACHE: np.ndarray | None = None
_SUITESPARSE_CACHE: dict[str, Any] | None = None


def _get_spe10_permx() -> np.ndarray:
    global _SPE10_CACHE
    if _SPE10_CACHE is None:
        with np.load(str(ASSETS_DIR / 'spe10_model2_permx.npz'), allow_pickle=False) as z:
            _SPE10_CACHE = np.asarray(z['permx'], dtype=np.float64)
    return _SPE10_CACHE


def _get_suitesparse_cache() -> dict[str, Any]:
    global _SUITESPARSE_CACHE
    if _SUITESPARSE_CACHE is None:
        with np.load(str(ASSETS_DIR / 'suitesparse_mesh24.npz'), allow_pickle=False) as z:
            _SUITESPARSE_CACHE = {k: z[k] for k in z.files}
    return _SUITESPARSE_CACHE


# ============================================================================
# 1. Pure-NumPy Scoring & Aggregation (zero SciPy dependency; safe for nexus/.venv)
# ============================================================================

def log10_kappa(kappa: float, cap: float = ERROR_CAP) -> float:
    """Map condition number kappa(ZA) >= 1 to bounded error min(log10(max(kappa, 1)), cap)."""
    if not math.isfinite(kappa) or kappa < 1.0 - 1e-6:
        return float(cap)
    return min(max(math.log10(max(float(kappa), 1.0)), 0.0), float(cap))


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Equal-weight mean over 6 families of equal-weight mean over 2 regimes of log10_kappa."""
    by_fam_reg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        val = float(r.get('log10_kappa', ERROR_CAP)) if r.get('ok') else ERROR_CAP
        if not math.isfinite(val):
            val = ERROR_CAP
        by_fam_reg[str(r['family'])][str(r['regime'])].append(val)
    families: dict[str, Any] = {}
    for fam in sorted(by_fam_reg):
        regs = {reg: float(np.mean(vals)) for reg, vals in sorted(by_fam_reg[fam].items())}
        families[fam] = {
            'mean_log10_kappa': float(np.mean(list(regs.values()))),
            'regimes': regs,
        }
    raw = float(np.mean([v['mean_log10_kappa'] for v in families.values()])) if families else ERROR_CAP
    return {'raw_error': raw, 'families': families}


def score_100(raw: float, weak: float, strong: float) -> float:
    """Monotone 0-100 mapping: weak U -> 0, strong W -> 50, exact LB (0) -> 100."""
    if not (math.isfinite(raw) and math.isfinite(weak) and math.isfinite(strong)) or not (0.0 < strong < weak):
        return 0.0
    if raw >= weak:
        return 0.0
    if raw >= strong:
        return 50.0 * (weak - raw) / (weak - strong)
    return max(0.0, min(100.0, 100.0 - 50.0 * raw / strong))


# ============================================================================
# 2. Canonical CSR Hashing, Serialization & Strict SWCDDM Verification
# ============================================================================

def canonicalize_csr(A: Any) -> Any:
    """Return canonical float64/int32 CSR with summed duplicates, no explicit zeros, sorted indices."""
    import scipy.sparse as sp

    M = sp.csr_matrix(A, dtype=np.float64, copy=True)
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    M.indptr = np.ascontiguousarray(M.indptr, dtype=np.int32)
    M.indices = np.ascontiguousarray(M.indices, dtype=np.int32)
    M.data = np.ascontiguousarray(M.data, dtype=np.float64)
    return M


def csr_sha256(A: Any) -> str:
    """Bit-exact SHA-256 hash of a CSR matrix in canonical little-endian format."""
    M = canonicalize_csr(A)
    h = hashlib.sha256()
    h.update(np.asarray(M.shape, dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(M.indptr, dtype='<i4').tobytes())
    h.update(np.ascontiguousarray(M.indices, dtype='<i4').tobytes())
    h.update(np.ascontiguousarray(M.data, dtype='<f8').tobytes())
    return h.hexdigest()


def save_input_npz(
    path: str | Path,
    A: Any,
    n_coarse_max: int = N_COARSE_MAX,
    gamma_max: float = 14.0,
    time_limit_s: float = 30.0,
) -> None:
    """Write canonical input.npz for `./run.sh input.npz output.npz`."""
    M = canonicalize_csr(A)
    np.savez(
        str(path),
        A_data=M.data,
        A_indices=M.indices,
        A_indptr=M.indptr,
        A_shape=np.asarray(M.shape, dtype=np.int64),
        n_coarse_max=np.int64(n_coarse_max),
        gamma_max=np.float64(gamma_max),
        time_limit_s=np.float64(time_limit_s),
    )


def load_input_npz(path: str | Path) -> tuple[Any, int, float, float]:
    """Load canonical CSR matrix A and numeric constraints from input.npz."""
    import scipy.sparse as sp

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
    return canonicalize_csr(A), n_coarse_max, gamma_max, time_limit_s


def save_output_npz(
    path: str | Path,
    P_list: list[Any],
    meta_levels: list[dict[str, Any]],
    perms: list[np.ndarray | None] | None = None,
) -> None:
    """Serialize a Galerkin AMG hierarchy to the exact output.npz schema."""
    L = len(P_list)
    if len(meta_levels) != L:
        raise ValueError(f'len(meta_levels)={len(meta_levels)} != len(P_list)={L}')
    arrays: dict[str, Any] = {
        'num_levels': np.int64(L),
        'meta_json': np.array(json.dumps({'levels': meta_levels}, separators=(',', ':'))),
    }
    for lv, P_raw in enumerate(P_list):
        P = canonicalize_csr(P_raw)
        arrays[f'P_{lv}_data'] = P.data
        arrays[f'P_{lv}_indices'] = P.indices
        arrays[f'P_{lv}_indptr'] = P.indptr
        arrays[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)
        if perms is not None and perms[lv] is not None:
            arrays[f'perm_{lv}'] = np.ascontiguousarray(perms[lv], dtype=np.int32)
    np.savez(str(path), **arrays)


def verify_swcddm(A: Any, name: str = '') -> dict[str, Any]:
    """Strictly verify A is symmetric weakly-chained diagonally dominant M-matrix (SWCDDM)."""
    import scipy.sparse.linalg as spla

    M = canonicalize_csr(A)
    n, m = M.shape
    if n != m or n < 2:
        raise ValueError(f'{name}: matrix not square n>=2 ({M.shape})')
    if not np.all(np.isfinite(M.data)):
        raise ValueError(f'{name}: non-finite entries in A')

    inf_norm = float(spla.norm(M, ord=np.inf))
    sym_err = float(spla.norm(M - M.T, ord=np.inf))
    if sym_err > 1e-10 * max(1.0, inf_norm):
        raise ValueError(f'{name}: not symmetric (err={sym_err:.3e})')

    diag = M.diagonal()
    if not np.all(diag > 0.0):
        raise ValueError(f'{name}: non-positive diagonal (min={float(np.min(diag)):.3e})')

    A_off = M.copy()
    A_off.setdiag(0.0)
    A_off.eliminate_zeros()
    if A_off.nnz > 0 and float(np.max(A_off.data)) > 1e-12:
        raise ValueError(f'{name}: positive off-diagonal ({float(np.max(A_off.data)):.3e})')

    row_abs_off = np.asarray(np.abs(A_off).sum(axis=1)).ravel()
    margin = diag - row_abs_off
    if float(np.min(margin)) < -1e-10 * float(np.max(diag)):
        raise ValueError(f'{name}: violates diagonal dominance (min margin={float(np.min(margin)):.3e})')

    strict_mask = margin > 1e-11 * np.maximum(diag, 1.0)
    if not np.any(strict_mask):
        raise ValueError(f'{name}: no strictly diagonally dominant row')

    visited = strict_mask.copy()
    queue = list(np.flatnonzero(strict_mask).tolist())
    indptr, indices = A_off.indptr, A_off.indices
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if not visited[v]:
                visited[v] = True
                queue.append(v)
    if not np.all(visited):
        raise ValueError(f'{name}: {int(np.sum(~visited))} rows not chained to SDD rows')

    return {
        'n': int(n),
        'nnz': int(M.nnz),
        'avg_deg': round(float(M.nnz) / n, 3),
        'sdd_frac': round(float(np.mean(strict_mask)), 5),
        'diag_ratio': float(np.max(diag) / np.min(diag)),
        'matrix_sha256': csr_sha256(M),
    }


# ============================================================================
# 3. Six Endorsed-Source SWCDDM Instance Families (with Hidden Permutation)
# ============================================================================

def permute_symmetric(A: Any, rng: np.random.Generator) -> Any:
    """Apply hidden uniform random symmetric permutation P A P^T to erase coordinate ordering."""
    import scipy.sparse as sp

    n = A.shape[0]
    perm = rng.permutation(n)
    P = sp.csr_matrix(
        (np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), perm.astype(np.int32))),
        shape=(n, n),
    )
    Ap = (P @ A @ P.T).tocsr()
    return canonicalize_csr(Ap)


def _graph_to_swcddm(n: int, rows: np.ndarray, cols: np.ndarray, weights: np.ndarray, pin_diag: np.ndarray) -> Any:
    """Construct symmetric SWCDDM matrix from undirected positive edge list + nonnegative Dirichlet pins."""
    import scipy.sparse as sp

    rows = np.asarray(rows, dtype=np.int32)
    cols = np.asarray(cols, dtype=np.int32)
    weights = np.asarray(weights, dtype=np.float64)
    mask = (rows != cols) & (weights > 0.0)
    r, c, w = rows[mask], cols[mask], weights[mask]
    W = sp.coo_matrix(
        (np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
        shape=(n, n),
        dtype=np.float64,
    ).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    A = sp.diags(deg + np.asarray(pin_diag, dtype=np.float64), format='csr') - W
    return canonicalize_csr(A)


def gen_aniso_swirl_2d(
    seed: int,
    m: int = 48,
    eps: float = 1e-4,
    swirl_scale: float = 1.0,
    bc_mode: int = 0,
) -> Any:
    """Family 1 (Source B): 2D rotated/spatially varying strongly anisotropic diffusion (9-pt M-matrix stencil).

    Classical AMG benchmark: Ruge & Stuben (SIAM 1987, §4.6-4.7); Stuben (Multigrid, Academic Press 2001,
    Appendix A §A.7-A.9); Notay (ETNA 37, 2010); Napov & Notay (SISC 34, 2012, §6: Ani2Da/Ani2Db).
    Anisotropy ratio eps pinned inside the published range [1e-4, 1e-2].
    """
    rng = np.random.default_rng(seed)
    n = m * m
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    base_angle = float(rng.uniform(0.38, 1.20))
    swirl = float(rng.uniform(0.75, 1.25)) * float(swirl_scale)

    ii, jj = np.meshgrid(np.arange(m), np.arange(m), indexing='ij')
    x = (ii + 0.5) / m
    y = (jj + 0.5) / m
    theta = base_angle + swirl * np.sin(np.pi * x + phase) * np.cos(np.pi * y)
    ct = np.cos(theta)
    st = np.sin(theta)

    rows_l, cols_l, w_l = [], [], []
    dirs = [
        (1, 0, 1.0, 0.0, 1.0),
        (0, 1, 0.0, 1.0, 1.0),
        (1, 1, math.sqrt(0.5), math.sqrt(0.5), 0.8),
        (1, -1, math.sqrt(0.5), -math.sqrt(0.5), 0.8),
    ]
    for di, dj, dx, dy, scale in dirs:
        ni = ii + di
        nj = jj + dj
        valid = (ni >= 0) & (ni < m) & (nj >= 0) & (nj < m)
        u = (ii[valid] * m + jj[valid]).astype(np.int32)
        v = (ni[valid] * m + nj[valid]).astype(np.int32)
        align = (dx * ct[valid] + dy * st[valid]) ** 2
        perp = (-dx * st[valid] + dy * ct[valid]) ** 2
        w = scale * ((align ** 4) + float(eps) * (perp + 0.05))
        rows_l.append(u)
        cols_l.append(v)
        w_l.append(w)

    pin = np.zeros((m, m), dtype=np.float64)
    seg = max(4, m // 5)
    if bc_mode == 0:
        pin[0, :seg] = 1.0
        pin[m - 1, m - seg:] = 1.0
    elif bc_mode == 1:
        pin[0, m // 3: 2 * m // 3] = 1.0
    else:
        c = max(2, m // 10)
        pin[:c, 0] = 1.0
        pin[m - c:, m - 1] = 1.0
        pin[0, m - c:] = 1.0
        pin[m - 1, :c] = 1.0

    A = _graph_to_swcddm(n, np.concatenate(rows_l), np.concatenate(cols_l), np.concatenate(w_l), pin.ravel())
    return permute_symmetric(A, rng)


def gen_jump_coeff_3d(
    seed: int,
    m: int = 14,
    contrast: float = 1e5,
    n_islands: int = 10,
    has_checker: bool = True,
) -> Any:
    """Family 2 (Source B): 3D discontinuous/jumping-coefficient elliptic PDE with harmonic face transmissibilities.

    Classical AMG benchmark: Alcouffe, Brandt, Dendy & Painter (SIAM J. Sci. Stat. Comput. 2(4), 1981,
    pp. 430-454); Dendy (SIAM J. Sci. Stat. Comput. 8(5), 1987, pp. 673-685); Stuben (Multigrid 2001,
    Appendix A); Napov & Notay (SISC 34, 2012, §6 Jump3D). Piecewise-constant contrasts in [1e4, 1e6].
    """
    rng = np.random.default_rng(seed)
    n = m * m * m
    a = np.ones((m, m, m), dtype=np.float64)

    for _ in range(int(n_islands)):
        x0, y0, z0 = rng.integers(1, max(2, m - 3), size=3)
        sx, sy, sz = rng.integers(2, min(5, max(3, m // 3)), size=3)
        a[x0:min(m - 1, x0 + sx), y0:min(m - 1, y0 + sy), z0:min(m - 1, z0 + sz)] = float(contrast)

    bx, by = rng.integers(2, max(3, m - 2), size=2)
    a[bx:min(m - 1, bx + 2), 1:m - 1, by:min(m - 1, by + 2)] = float(contrast)
    if has_checker:
        cz = int(rng.integers(3, max(4, m - 3)))
        ii, jj = np.meshgrid(np.arange(2, m - 2), np.arange(2, m - 2), indexing='ij')
        mask_c = ((ii + jj) % 2 == 0)
        a[ii[mask_c], jj[mask_c], cz] = float(contrast)

    idx_grid = np.arange(n, dtype=np.int32).reshape((m, m, m))
    rows_l, cols_l, w_l = [], [], []
    au, av = a[:-1, :, :], a[1:, :, :]
    rows_l.append(idx_grid[:-1, :, :].ravel())
    cols_l.append(idx_grid[1:, :, :].ravel())
    w_l.append((2.0 * au * av / (au + av)).ravel())

    au, av = a[:, :-1, :], a[:, 1:, :]
    rows_l.append(idx_grid[:, :-1, :].ravel())
    cols_l.append(idx_grid[:, 1:, :].ravel())
    w_l.append((2.0 * au * av / (au + av)).ravel())

    au, av = a[:, :, :-1], a[:, :, 1:]
    rows_l.append(idx_grid[:, :, :-1].ravel())
    cols_l.append(idx_grid[:, :, 1:].ravel())
    w_l.append((2.0 * au * av / (au + av)).ravel())

    pin = np.zeros((m, m, m), dtype=np.float64)
    pad = max(4, m // 3)
    pin[0, :pad, :pad] = 2.0 * a[0, :pad, :pad]
    pin[m - 1, m - pad:, m - pad:] = 2.0 * a[m - 1, m - pad:, m - pad:]

    A = _graph_to_swcddm(n, np.concatenate(rows_l), np.concatenate(cols_l), np.concatenate(w_l), pin.ravel())
    return permute_symmetric(A, rng)


def gen_spe10_channel_2d(
    seed: int,
    ny: int = 48,
) -> Any:
    """Family 3 (Source A): Real SPE10 Model 2 Upper Ness 2D permeability layers, TPFA M-matrix.

    Public dataset: Tenth SPE Comparative Solution Project, Model 2 (Christie & Blunt, SPE Reservoir
    Evaluation & Engineering 4(4), 2001, pp. 308-317; OPM opm-data SPE10MODEL2_PERM.INC).
    Extracts a contiguous 60 x ny slice from the 50 Upper Ness fluvial channel layers (layers 36-85,
    0-indexed 35..84), discretizes with exact two-point flux approximation (dx = 20 ft, dy = 10 ft),
    and pins standard five-spot corner/center wells.
    """
    permx = _get_spe10_permx()  # (60, 220, 85)
    rng = np.random.default_rng(seed)
    layer = int(rng.integers(35, 85))
    nx = 60
    ny_i = int(ny)
    y0 = int(rng.integers(0, 220 - ny_i + 1))
    perm = permx[:, y0:y0 + ny_i, layer].astype(np.float64)

    n = nx * ny_i
    idx_grid = np.arange(n, dtype=np.int32).reshape((nx, ny_i))
    # Physical cell dimensions: dx = 20 ft, dy = 10 ft -> dy/dx = 0.5, dx/dy = 2.0
    au, av = perm[:-1, :], perm[1:, :]
    rx, cx = idx_grid[:-1, :].ravel(), idx_grid[1:, :].ravel()
    wx = (0.5 * 2.0 * au * av / (au + av)).ravel()

    au, av = perm[:, :-1], perm[:, 1:]
    ry, cy = idx_grid[:, :-1].ravel(), idx_grid[:, 1:].ravel()
    wy = (2.0 * 2.0 * au * av / (au + av)).ravel()

    pin = np.zeros((nx, ny_i), dtype=np.float64)
    for (wi, wj) in ((0, 0), (nx - 1, 0), (0, ny_i - 1), (nx - 1, ny_i - 1), (nx // 2, ny_i // 2)):
        pin[wi, wj] = 2.0 * perm[wi, wj]

    A = _graph_to_swcddm(n, np.concatenate([rx, ry]), np.concatenate([cx, cy]), np.concatenate([wx, wy]), pin.ravel())
    return permute_symmetric(A, rng)


def gen_stretched_graded_2d(
    seed: int,
    m: int = 48,
    beta_lo: float = 2.8,
    beta_hi: float = 3.6,
    bc_mode: int = 0,
) -> Any:
    """Family 4 (Source B): 2D boundary-layer stretched FV Poisson on a Vinokur tanh-graded mesh.

    Classical benchmark: Vinokur (J. Comput. Phys. 50(2), 1983, pp. 215-234) tanh(beta*t)/tanh(beta)
    stretching with beta in [2.5, 4.0] (aspect ratios ~50:1 to ~500:1); Stuben (Multigrid 2001,
    Appendix A §A.9.1) & Trottenberg-Oosterlee-Schuller (Multigrid, Academic Press 2001).
    Pure 5-point cell-centered finite-volume discretization.
    """
    rng = np.random.default_rng(seed)
    n = m * m
    t = np.linspace(-1.0, 1.0, m + 1)
    beta_x = float(rng.uniform(beta_lo, beta_hi))
    beta_y = float(rng.uniform(beta_lo, beta_hi))
    xc = 0.5 * (1.0 + np.tanh(beta_x * t) / np.tanh(beta_x))
    yc = 0.5 * (1.0 + np.tanh(beta_y * t) / np.tanh(beta_y))
    hx = np.diff(xc)
    hy = np.diff(yc)

    idx_grid = np.arange(n, dtype=np.int32).reshape((m, m))
    dx = 0.5 * (hx[:-1] + hx[1:])[:, None]
    wx = (hy[None, :] / dx).ravel()
    rx, cx = idx_grid[:-1, :].ravel(), idx_grid[1:, :].ravel()

    dy = 0.5 * (hy[:-1] + hy[1:])[None, :]
    wy = (hx[:, None] / dy).ravel()
    ry, cy = idx_grid[:, :-1].ravel(), idx_grid[:, 1:].ravel()

    pin = np.zeros((m, m), dtype=np.float64)
    if bc_mode == 0:
        pin[0, :] = hy / hx[0]
        pin[m - 1, :] = hy / hx[m - 1]
    else:
        half = m // 2
        pin[0, :half] = hy[:half] / hx[0]
        pin[m - 1, half:] = hy[half:] / hx[m - 1]

    A = _graph_to_swcddm(n, np.concatenate([rx, ry]), np.concatenate([cx, cy]), np.concatenate([wx, wy]), pin.ravel())
    return permute_symmetric(A, rng)


def gen_suitesparse_graph(
    seed: int,
    bucket: int = 0,
    pin_frac: float = 0.005,
) -> Any:
    """Family 5 (Source A): Graph Laplacians of real graphs from the SuiteSparse Matrix Collection.

    Public dataset: Davis & Hu (ACM Trans. Math. Softw. 38(1), 2011); undirected positive-weight graph
    Laplacian conversion following Livne & Brandt (LAMG, SIAM J. Sci. Comput. 34(4), 2012, §5.1).
    24 real bounded-degree (max_deg <= 19) FEM/mesh/power-grid/road graphs in 6 size buckets
    (4 graphs per bucket, n in [1961, 6691]); sparse Dirichlet pins at max(5, round(pin_frac * n))
    vertices make L strictly SWCDDM, followed by hidden permutation.
    """
    ss = _get_suitesparse_cache()
    rng = np.random.default_rng(seed)
    slot = int(rng.integers(0, 4))
    gidx = int(bucket) * 4 + slot
    key = f'g{gidx:02d}'
    n = int(ss[f'{key}_n'])
    r = np.asarray(ss[f'{key}_r'], dtype=np.int32)
    c = np.asarray(ss[f'{key}_c'], dtype=np.int32)
    w = np.asarray(ss[f'{key}_w'], dtype=np.float64)

    deg = np.zeros(n, dtype=np.float64)
    np.add.at(deg, r, w)
    np.add.at(deg, c, w)
    k_pin = max(5, int(round(float(pin_frac) * n)))
    pinned = rng.choice(n, size=k_pin, replace=False)
    pin = np.zeros(n, dtype=np.float64)
    pin[pinned] = deg[pinned]

    A = _graph_to_swcddm(n, r, c, w, pin)
    return permute_symmetric(A, rng)


def gen_cutcell_neumann_2d(
    seed: int,
    m: int = 66,
    k_lobe: int = 4,
    n_holes: int = 1,
    min_face_w: float = 1e-4,
) -> Any:
    """Family 6 (Source B): Purvis-Burkhalter / Johansen-Colella 2D Cartesian cut-cell FV Poisson.

    Classical benchmark: Purvis & Burkhalter (AIAA J. 17(11), 1979, pp. 1170-1177); Johansen & Colella
    (J. Comput. Phys. 147(1), 1998, pp. 60-85: irregular multi-lobed domain with circular holes);
    Ng, Min & Gibou (J. Comput. Phys. 228(23), 2009: linear open-face aperture fraction FV Poisson).
    """
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph

    rng = np.random.default_rng(seed)
    amp = float(rng.uniform(0.18, 0.26))
    ph = float(rng.uniform(0.0, 2.0 * np.pi))
    holes: list[tuple[float, float, float]] = []
    if int(n_holes) == 1:
        hx0, hy0 = rng.uniform(-0.15, 0.15, size=2)
        holes.append((float(hx0), float(hy0), float(rng.uniform(0.20, 0.27))))
    else:
        ang_h = float(rng.uniform(0.0, np.pi))
        off = float(rng.uniform(0.26, 0.32))
        r1 = float(rng.uniform(0.14, 0.18))
        r2 = float(rng.uniform(0.14, 0.18))
        holes.append((off * math.cos(ang_h), off * math.sin(ang_h), r1))
        holes.append((-off * math.cos(ang_h), -off * math.sin(ang_h), r2))

    def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.hypot(x, y)
        ang = np.arctan2(y, x)
        r_outer = 0.78 + amp * np.cos(int(k_lobe) * ang + ph)
        ok = r < r_outer
        for hx, hy, rh in holes:
            ok &= np.hypot(x - hx, y - hy) > rh
        return ok

    h = 2.0 / m
    coords = -1.0 + (np.arange(m) + 0.5) * h
    sub = (np.arange(4) + 0.5) / 4.0 - 0.5
    xs_sub = coords[:, None] + sub[None, :] * h
    ys_sub = coords[:, None] + sub[None, :] * h
    XX = xs_sub[:, None, :, None]
    YY = ys_sub[None, :, None, :]
    active = np.any(inside(XX, YY), axis=(2, 3))

    cell_id = -np.ones((m, m), dtype=np.int32)
    nodes = np.argwhere(active)
    cell_id[nodes[:, 0], nodes[:, 1]] = np.arange(len(nodes), dtype=np.int32)

    qpts = (np.arange(64) + 0.5) / 64.0 - 0.5
    rows_l, cols_l, w_l = [], [], []
    vi, vj = np.nonzero((cell_id[:-1, :] >= 0) & (cell_id[1:, :] >= 0))
    if len(vi) > 0:
        xf = (coords[vi] + 0.5 * h)[:, None]
        yf = coords[vj][:, None] + qpts[None, :] * h
        frac = np.mean(inside(xf, yf), axis=1)
        pos = frac > 0.0
        if np.any(pos):
            w = np.maximum(frac[pos], float(min_face_w))
            rows_l.append(cell_id[vi[pos], vj[pos]])
            cols_l.append(cell_id[vi[pos] + 1, vj[pos]])
            w_l.append(w)

    hi, hj = np.nonzero((cell_id[:, :-1] >= 0) & (cell_id[:, 1:] >= 0))
    if len(hi) > 0:
        xf = coords[hi][:, None] + qpts[None, :] * h
        yf = (coords[hj] + 0.5 * h)[:, None]
        frac = np.mean(inside(xf, yf), axis=1)
        pos = frac > 0.0
        if np.any(pos):
            w = np.maximum(frac[pos], float(min_face_w))
            rows_l.append(cell_id[hi[pos], hj[pos]])
            cols_l.append(cell_id[hi[pos], hj[pos] + 1])
            w_l.append(w)

    n_raw = len(nodes)
    rows = np.concatenate(rows_l)
    cols = np.concatenate(cols_l)
    weights = np.concatenate(w_l)
    W = sp.coo_matrix(
        (np.concatenate([weights, weights]), (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
        shape=(n_raw, n_raw),
        dtype=np.float64,
    ).tocsr()
    _, labels = csgraph.connected_components(W, directed=False)
    best_comp = int(np.argmax(np.bincount(labels)))
    keep = np.flatnonzero(labels == best_comp)
    W = W[keep][:, keep].tocsr()
    kept_nodes = nodes[keep]
    n = len(keep)

    pin = np.zeros(n, dtype=np.float64)
    xs_k = coords[kept_nodes[:, 0]]
    ys_k = coords[kept_nodes[:, 1]]
    ang_k = np.arctan2(ys_k, xs_k)
    r_k = np.hypot(xs_k, ys_k)
    ang_mask = np.abs(ang_k - 0.3) < 0.14
    if np.any(ang_mask):
        r_thr = float(np.percentile(r_k[ang_mask], 82))
        wedge = ang_mask & (r_k >= r_thr)
    else:
        wedge = np.zeros(n, dtype=bool)
        wedge[int(np.argmax(r_k))] = True
    pin[wedge] = 0.01

    deg = np.asarray(W.sum(axis=1)).ravel()
    A = sp.diags(deg + pin, format='csr') - W
    return permute_symmetric(canonicalize_csr(A), rng)


def generate_instance(spec: dict[str, Any]) -> Any:
    """Reconstruct exact SWCDDM CSR matrix from an instance metadata spec dict."""
    fam = str(spec['family'])
    seed = int(spec['seed'])
    if fam == 'aniso_swirl_2d':
        return gen_aniso_swirl_2d(
            seed=seed,
            m=int(spec['m']),
            eps=float(spec['eps']),
            swirl_scale=float(spec['swirl_scale']),
            bc_mode=int(spec['bc_mode']),
        )
    if fam == 'jump_coeff_3d':
        return gen_jump_coeff_3d(
            seed=seed,
            m=int(spec['m']),
            contrast=float(spec['contrast']),
            n_islands=int(spec['n_islands']),
            has_checker=bool(spec['has_checker']),
        )
    if fam == 'spe10_channel_2d':
        return gen_spe10_channel_2d(
            seed=seed,
            ny=int(spec['ny']),
        )
    if fam == 'stretched_graded_2d':
        return gen_stretched_graded_2d(
            seed=seed,
            m=int(spec['m']),
            beta_lo=float(spec['beta_lo']),
            beta_hi=float(spec['beta_hi']),
            bc_mode=int(spec['bc_mode']),
        )
    if fam == 'suitesparse_graph':
        return gen_suitesparse_graph(
            seed=seed,
            bucket=int(spec['bucket']),
            pin_frac=float(spec.get('pin_frac', 0.005)),
        )
    if fam == 'cutcell_neumann_2d':
        return gen_cutcell_neumann_2d(
            seed=seed,
            m=int(spec['m']),
            k_lobe=int(spec['k_lobe']),
            n_holes=int(spec['n_holes']),
            min_face_w=float(spec['min_face_w']),
        )
    raise ValueError(f'unknown family {fam!r}')


# ============================================================================
# 4. Strict Galerkin Hierarchy Builder (Generalized AMLI Cycle) & Lanczos
# ============================================================================

def default_stationary_poly(gamma: int) -> list[float]:
    """Coefficients [c_1, ..., c_gamma] of 1 - (1 - t)^gamma = sum_{j=1}^gamma (-1)^(j-1) C(gamma, j) t^j."""
    if gamma == 1:
        return [1.0]
    if gamma == 2:
        return [2.0, -1.0]
    return [float(((-1) ** (j - 1)) * math.comb(gamma, j)) for j in range(1, gamma + 1)]


@dataclass
class SmootherSpec:
    kind: str  # 'l1_jacobi', 'jacobi', 'ssor', 'chebyshev'
    nu: int = 1
    omega: float = 1.0
    degree: int = 1
    lmin: float = 0.1
    lmax: float = 2.0
    perm: np.ndarray | None = None

    @property
    def sweeps_eff(self) -> int:
        if self.kind == 'chebyshev':
            return int(self.nu) * int(self.degree)
        return int(self.nu)


def _lower_bound_lmax_dinv_a(A: Any, n_steps: int = 20) -> float:
    """Deterministic power-iteration lower bound on lambda_max(D^{-1/2} A D^{-1/2})."""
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


class VerifiedGalerkinAMG:
    """Evaluator-side strict Galerkin hierarchy with generalized AMLI coarse-grid polynomial.

    Recomputes exact A_{l+1} = P_l^T A_l P_l, enforces exact smoother legality, coarsest-grid cap,
    SPD Cholesky, per-level AMLI polynomial p_l (degree <= gamma_l, p_l(0) = 0), and unchanged exact
    recursive cycle work budget.
    """

    def __init__(
        self,
        A0: Any,
        P_list: list[Any],
        smoothers: list[SmootherSpec],
        gammas: list[int],
        polys: list[list[float]] | None = None,
        n_coarse_max: int = N_COARSE_MAX,
        gamma_max: float | None = None,
    ):
        A_cur = canonicalize_csr(A0)
        self.A_list: list[Any] = [A_cur]
        self.P_list: list[Any] = []
        self.PT_list: list[Any] = []
        self.smoothers: list[SmootherSpec] = []
        self.gammas: list[int] = []
        self.polys: list[list[float]] = []
        self._smooth_cache: list[dict[str, Any]] = []

        L = len(P_list)
        if L > MAX_LEVELS:
            raise ValueError(f'num_levels={L} exceeds MAX_LEVELS={MAX_LEVELS}')
        if len(smoothers) != L or len(gammas) != L:
            raise ValueError('Mismatched lengths of P_list, smoothers, gammas')
        if polys is not None and len(polys) != L:
            raise ValueError('Mismatched length of polys')

        for lv in range(L):
            P = canonicalize_csr(P_list[lv])
            n_f, n_c = P.shape
            if n_f != A_cur.shape[0] or not (1 <= n_c < n_f):
                raise ValueError(f'Level {lv}: invalid P shape {P.shape} for n={A_cur.shape[0]}')
            if P.nnz == 0 or not np.all(np.isfinite(P.data)):
                raise ValueError(f'Level {lv}: P has zero nnz or non-finite entries')

            g = gammas[lv]
            if isinstance(g, bool) or not isinstance(g, int) or not (1 <= g <= MAX_GAMMA):
                raise ValueError(f'Level {lv}: gamma must be int in [1, {MAX_GAMMA}], got {g!r}')

            if polys is None or polys[lv] is None:
                p_coeffs = default_stationary_poly(g)
            else:
                raw_p = polys[lv]
                if not isinstance(raw_p, (list, tuple)) or not (1 <= len(raw_p) <= g):
                    raise ValueError(f'Level {lv}: poly must be a list of 1..{g} finite floats')
                p_coeffs = []
                for c in raw_p:
                    if isinstance(c, bool) or not isinstance(c, (int, float, np.number)):
                        raise ValueError(f'Level {lv}: non-numeric poly coefficient {c!r}')
                    cf = float(c)
                    if not math.isfinite(cf):
                        raise ValueError(f'Level {lv}: non-finite poly coefficient {c!r}')
                    p_coeffs.append(cf)

            sm = smoothers[lv]
            if sm.sweeps_eff < 1 or sm.sweeps_eff > MAX_SWEEPS:
                raise ValueError(f'Level {lv}: effective sweeps {sm.sweeps_eff} outside [1, {MAX_SWEEPS}]')

            self.P_list.append(P)
            PT = canonicalize_csr(P.T)
            self.PT_list.append(PT)
            self.smoothers.append(sm)
            self.gammas.append(int(g))
            self.polys.append(p_coeffs)
            self._smooth_cache.append(self._prepare_smoother(A_cur, sm, lv))

            A_next = (PT @ A_cur @ P).tocsr()
            A_next = 0.5 * (A_next + A_next.T)
            A_next = canonicalize_csr(A_next)
            if not np.all(np.isfinite(A_next.data)):
                raise ValueError(f'Level {lv + 1}: non-finite entries in Galerkin matrix A_{lv + 1}')
            if not np.all(A_next.diagonal() > 0.0):
                raise ValueError(f'Level {lv + 1}: non-positive diagonal in Galerkin matrix A_{lv + 1}')
            self.A_list.append(A_next)
            A_cur = A_next

        n_coarse = self.A_list[-1].shape[0]
        if n_coarse > int(n_coarse_max):
            raise ValueError(f'Coarsest size {n_coarse} exceeds n_coarse_max={n_coarse_max}')
        self.n_coarse = int(n_coarse)
        self.num_levels = int(L)

        Ac_dense = self.A_list[-1].toarray()
        try:
            self.L_coarse = np.linalg.cholesky(Ac_dense)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Coarsest Galerkin matrix A_L is not SPD') from exc

        self.work_units = self._compute_cycle_work()
        self.cycle_complexity = self.work_units / float(self.A_list[0].nnz)
        self.op_complexity = sum(int(M.nnz) for M in self.A_list) / float(self.A_list[0].nnz)
        if gamma_max is not None and self.cycle_complexity > float(gamma_max) + 1e-12:
            raise ValueError(f'Cycle complexity {self.cycle_complexity:.4f} exceeds budget {gamma_max}')

    def _prepare_smoother(self, A: Any, sm: SmootherSpec, lv: int) -> dict[str, Any]:
        import scipy.sparse as sp

        n = A.shape[0]
        diag = A.diagonal().copy()
        if not np.all(diag > 0.0):
            raise ValueError(f'Level {lv}: non-positive diagonal in A_{lv}')

        if sm.kind == 'l1_jacobi':
            l1 = np.asarray(np.abs(A).sum(axis=1)).ravel()
            return {'inv_d': 1.0 / l1}

        if sm.kind == 'jacobi':
            if not (math.isfinite(sm.omega) and 0.0 < sm.omega < 2.0):
                raise ValueError(f'Level {lv}: invalid Jacobi omega={sm.omega}')
            lmax_lb = _lower_bound_lmax_dinv_a(A)
            if sm.omega * lmax_lb >= 2.0 - 1e-12:
                raise ValueError(
                    f'Level {lv}: Jacobi omega={sm.omega:.4f} violates SPD bound (omega*lmax={sm.omega * lmax_lb:.4f} >= 2)'
                )
            return {'inv_d': sm.omega / diag}

        if sm.kind == 'ssor':
            if not (math.isfinite(sm.omega) and 0.0 < sm.omega < 2.0):
                raise ValueError(f'Level {lv}: invalid SSOR omega={sm.omega}')
            if sm.perm is not None:
                p = np.asarray(sm.perm)
                if p.ndim != 1 or p.shape[0] != n or not np.issubdtype(p.dtype, np.integer):
                    raise ValueError(f'Level {lv}: invalid SSOR perm shape/dtype')
                p = p.astype(np.int32, copy=False)
                if not np.array_equal(np.sort(p), np.arange(n, dtype=np.int32)):
                    raise ValueError(f'Level {lv}: SSOR perm is not a valid permutation of 0..{n - 1}')
                P_ord = sp.csr_matrix(
                    (np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), p)),
                    shape=(n, n),
                )
                Ao = canonicalize_csr(P_ord @ A @ P_ord.T)
            else:
                p = None
                Ao = A
            d_o = Ao.diagonal()
            L = (sp.tril(Ao, k=-1, format='csr') + sp.diags(d_o / sm.omega, format='csr')).tocsr()
            L.sort_indices()
            U = L.T.tocsr()
            U.sort_indices()
            return {'L': L, 'U': U, 'perm': p, 'Ao': Ao}

        if sm.kind == 'chebyshev':
            if not (math.isfinite(sm.lmin) and math.isfinite(sm.lmax) and 0.0 < sm.lmin < sm.lmax):
                raise ValueError(f'Level {lv}: invalid Chebyshev interval [{sm.lmin}, {sm.lmax}]')
            if sm.degree < 1 or sm.nu < 1:
                raise ValueError(f'Level {lv}: invalid Chebyshev degree={sm.degree}, nu={sm.nu}')
            k = int(sm.degree)
            theta = (2.0 * np.arange(k, dtype=np.float64) + 1.0) * math.pi / (2.0 * k)
            roots = 0.5 * (sm.lmax + sm.lmin) + 0.5 * (sm.lmax - sm.lmin) * np.cos(theta)
            lmax_lb = _lower_bound_lmax_dinv_a(A)
            poly_val = float(np.prod(1.0 - lmax_lb / roots))
            if abs(poly_val) >= 1.0 - 1e-12:
                raise ValueError(
                    f'Level {lv}: Chebyshev polynomial unstable at lmax_lb={lmax_lb:.4f} (|p|={abs(poly_val):.4f} >= 1)'
                )
            return {'inv_d': 1.0 / diag, 'weights': 1.0 / roots}

        raise ValueError(f'Level {lv}: unknown smoother {sm.kind!r}')

    def _compute_cycle_work(self) -> float:
        L = len(self.P_list)
        w = float(self.A_list[L].shape[0] ** 2)
        for lv in range(L - 1, -1, -1):
            w = (
                (2.0 * float(self.smoothers[lv].sweeps_eff) + 1.0) * float(self.A_list[lv].nnz)
                + 2.0 * float(self.P_list[lv].nnz)
                + float(self.gammas[lv]) * w
            )
        return w

    def _smooth_pre(self, lv: int, b: np.ndarray) -> np.ndarray:
        """Apply pre-smoother starting from x = 0."""
        import scipy.sparse.linalg as spla

        A = self.A_list[lv]
        sm = self.smoothers[lv]
        c = self._smooth_cache[lv]
        if sm.kind in ('l1_jacobi', 'jacobi'):
            inv_d = c['inv_d']
            x = inv_d * b
            for _ in range(sm.nu - 1):
                x = x + inv_d * (b - A @ x)
            return x
        if sm.kind == 'ssor':
            p = c['perm']
            bo, Ao = (b[p], c['Ao']) if p is not None else (b, A)
            L = c['L']
            xo = spla.spsolve_triangular(L, bo, lower=True)
            for _ in range(sm.nu - 1):
                xo = xo + spla.spsolve_triangular(L, bo - Ao @ xo, lower=True)
            if p is not None:
                out = np.empty_like(b)
                out[p] = xo
                return out
            return xo
        if sm.kind == 'chebyshev':
            inv_d = c['inv_d']
            weights = c['weights']
            x = np.zeros_like(b)
            first = True
            for _ in range(sm.nu):
                for w in weights:
                    if first:
                        x = (w * inv_d) * b
                        first = False
                    else:
                        x = x + (w * inv_d) * (b - A @ x)
            return x
        raise RuntimeError('unreachable')

    def _smooth_post(self, lv: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Apply adjoint post-smoother."""
        import scipy.sparse.linalg as spla

        A = self.A_list[lv]
        sm = self.smoothers[lv]
        c = self._smooth_cache[lv]
        if sm.kind in ('l1_jacobi', 'jacobi'):
            inv_d = c['inv_d']
            for _ in range(sm.nu):
                x = x + inv_d * (b - A @ x)
            return x
        if sm.kind == 'ssor':
            p = c['perm']
            xo, bo, Ao = (x[p].copy(), b[p], c['Ao']) if p is not None else (x.copy(), b, A)
            U = c['U']
            for _ in range(sm.nu):
                xo = xo + spla.spsolve_triangular(U, bo - Ao @ xo, lower=False)
            if p is not None:
                out = np.empty_like(x)
                out[p] = xo
                return out
            return xo
        if sm.kind == 'chebyshev':
            inv_d = c['inv_d']
            weights = c['weights']
            for _ in range(sm.nu):
                for w in reversed(weights):
                    x = x + (w * inv_d) * (b - A @ x)
            return x
        raise RuntimeError('unreachable')

    def _apply_coarse_poly(self, lv: int, rc: np.ndarray) -> np.ndarray:
        """Apply p_lv(B_{lv+1} A_{lv+1}) A_{lv+1}^{-1} rc = sum_{j=0}^{d-1} c_{j+1} (B_{lv+1} A_{lv+1})^j B_{lv+1} rc."""
        coeffs = self.polys[lv]
        d = len(coeffs)
        if d == 1:
            c1 = coeffs[0]
            ec = self._cycle(lv + 1, rc)
            return ec if c1 == 1.0 else c1 * ec
        if d == 2 and coeffs[0] == 2.0 and coeffs[1] == -1.0:
            # Exact v2 W-cycle evaluation: p(t) = 2t - t^2 = 1 - (1 - t)^2
            Ac = self.A_list[lv + 1]
            ec = self._cycle(lv + 1, rc)
            return ec + self._cycle(lv + 1, rc - Ac @ ec)
        # General Horner evaluation using d calls to B_{lv+1} and d-1 calls to A_{lv+1}
        Ac = self.A_list[lv + 1]
        y = self._cycle(lv + 1, coeffs[d - 1] * rc)
        for j in range(d - 2, -1, -1):
            y = self._cycle(lv + 1, coeffs[j] * rc + Ac @ y)
        return y

    def _cycle(self, lv: int, b: np.ndarray) -> np.ndarray:
        if lv == len(self.P_list):
            y = np.linalg.solve(self.L_coarse, b)
            return np.linalg.solve(self.L_coarse.T, y)
        x = self._smooth_pre(lv, b)
        r = b - self.A_list[lv] @ x
        rc = self.PT_list[lv] @ r
        ec = self._apply_coarse_poly(lv, rc)
        x = x + self.P_list[lv] @ ec
        return self._smooth_post(lv, x, b)

    def apply(self, b: np.ndarray) -> np.ndarray:
        return self._cycle(0, np.asarray(b, dtype=np.float64))


def _load_csr_from_npz(data_map: Any, lv: int) -> Any:
    import scipy.sparse as sp

    keys = (f'P_{lv}_data', f'P_{lv}_indices', f'P_{lv}_indptr', f'P_{lv}_shape')
    for k in keys:
        if k not in data_map:
            raise ValueError(f'Missing key {k!r} in output.npz')
    shape_arr = np.asarray(data_map[f'P_{lv}_shape']).ravel()
    if shape_arr.shape != (2,) or not np.issubdtype(shape_arr.dtype, np.integer):
        raise ValueError(f'Level {lv}: P_{lv}_shape must be 2-element integer array')
    n_f, n_c = int(shape_arr[0]), int(shape_arr[1])
    if n_f < 1 or n_c < 1:
        raise ValueError(f'Level {lv}: non-positive P shape ({n_f}, {n_c})')

    data = np.asarray(data_map[f'P_{lv}_data'], dtype=np.float64)
    indices = np.asarray(data_map[f'P_{lv}_indices'])
    indptr = np.asarray(data_map[f'P_{lv}_indptr'])

    if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError(f'Level {lv}: CSR arrays must be 1D')
    if not (np.issubdtype(indices.dtype, np.integer) and np.issubdtype(indptr.dtype, np.integer)):
        raise ValueError(f'Level {lv}: CSR indices/indptr must have integer dtype')
    if len(indptr) != n_f + 1:
        raise ValueError(f'Level {lv}: indptr length {len(indptr)} != n_f + 1 ({n_f + 1})')
    if len(indices) != len(data):
        raise ValueError(f'Level {lv}: len(indices)={len(indices)} != len(data)={len(data)}')
    if int(indptr[0]) != 0 or int(indptr[-1]) != len(data) or np.any(np.diff(indptr) < 0):
        raise ValueError(f'Level {lv}: invalid CSR indptr monotonicity/bounds')
    if len(indices) > 0 and (int(np.min(indices)) < 0 or int(np.max(indices)) >= n_c):
        raise ValueError(f'Level {lv}: CSR column indices out of [0, {n_c})')
    if not np.all(np.isfinite(data)):
        raise ValueError(f'Level {lv}: non-finite entries in P_{lv}_data')

    return sp.csr_matrix(
        (data, indices.astype(np.int32, copy=False), indptr.astype(np.int32, copy=False)),
        shape=(n_f, n_c),
    )


def build_and_check_hierarchy(
    A0: Any,
    out_npz: str | Path | dict[str, Any],
    n_coarse_max: int = N_COARSE_MAX,
    gamma_max: float | None = None,
) -> VerifiedGalerkinAMG:
    """Load, validate, and construct a VerifiedGalerkinAMG from output.npz (path or mapping)."""
    close_ctx = None
    if isinstance(out_npz, (str, Path)):
        close_ctx = np.load(str(out_npz), allow_pickle=False)
        data_map = {k: close_ctx[k] for k in close_ctx.files}
    elif isinstance(out_npz, dict):
        data_map = out_npz
    else:
        data_map = {k: out_npz[k] for k in out_npz.files}

    try:
        if 'num_levels' not in data_map or 'meta_json' not in data_map:
            raise ValueError('output.npz missing required keys num_levels or meta_json')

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
        if not isinstance(meta, dict) or not isinstance(meta.get('levels'), list):
            raise ValueError('meta_json must be a JSON object with a "levels" list')
        levels_meta = meta['levels']
        if len(levels_meta) != L:
            raise ValueError(f'len(meta_json["levels"])={len(levels_meta)} != num_levels={L}')

        P_list: list[Any] = []
        smoothers: list[SmootherSpec] = []
        gammas: list[int] = []
        polys: list[list[float]] = []

        for lv in range(L):
            P_list.append(_load_csr_from_npz(data_map, lv))
            lm = levels_meta[lv]
            if not isinstance(lm, dict):
                raise ValueError(f'Level {lv}: metadata entry must be an object')

            kind = str(lm.get('smoother', ''))
            gamma = lm.get('gamma', 1)
            if isinstance(gamma, bool) or not isinstance(gamma, int) or not (1 <= gamma <= MAX_GAMMA):
                raise ValueError(f'Level {lv}: gamma must be int in [1, {MAX_GAMMA}], got {gamma!r}')

            poly_raw = lm.get('poly', None)
            if poly_raw is None:
                poly_lv = default_stationary_poly(gamma)
            else:
                if not isinstance(poly_raw, list) or not (1 <= len(poly_raw) <= gamma):
                    raise ValueError(f'Level {lv}: poly must be a list of 1..{gamma} finite floats')
                poly_lv = []
                for c in poly_raw:
                    if isinstance(c, bool) or not isinstance(c, (int, float)):
                        raise ValueError(f'Level {lv}: non-numeric poly coefficient {c!r}')
                    cf = float(c)
                    if not math.isfinite(cf):
                        raise ValueError(f'Level {lv}: non-finite poly coefficient {c!r}')
                    poly_lv.append(cf)

            def _get_int(name: str, default: int) -> int:
                val = lm.get(name, default)
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f'Level {lv}: {name} must be int, got {val!r}')
                return int(val)

            if kind == 'l1_jacobi':
                nu = _get_int('nu', _get_int('sweeps', 1)) if 'nu' in lm or 'sweeps' in lm else 1
                sm = SmootherSpec(kind='l1_jacobi', nu=nu)
            elif kind == 'jacobi':
                nu = _get_int('nu', _get_int('sweeps', 1)) if 'nu' in lm or 'sweeps' in lm else 1
                omega = float(lm.get('omega', 2.0 / 3.0))
                sm = SmootherSpec(kind='jacobi', nu=nu, omega=omega)
            elif kind == 'ssor':
                nu = _get_int('nu', _get_int('sweeps', 1)) if 'nu' in lm or 'sweeps' in lm else 1
                omega = float(lm.get('omega', 1.0))
                perm: np.ndarray | None = None
                if f'perm_{lv}' in data_map:
                    perm = np.asarray(data_map[f'perm_{lv}'])
                elif lm.get('perm') is not None:
                    perm = np.asarray(lm['perm'])
                sm = SmootherSpec(kind='ssor', nu=nu, omega=omega, perm=perm)
            elif kind == 'chebyshev':
                if 'degree' in lm:
                    degree = _get_int('degree', 1)
                    nu = _get_int('nu', 1)
                else:
                    degree = _get_int('nu', _get_int('sweeps', 1))
                    nu = 1
                if 'lmin' not in lm or 'lmax' not in lm:
                    raise ValueError(f'Level {lv}: chebyshev requires lmin and lmax')
                sm = SmootherSpec(
                    kind='chebyshev',
                    nu=nu,
                    degree=degree,
                    lmin=float(lm['lmin']),
                    lmax=float(lm['lmax']),
                )
            else:
                raise ValueError(f'Level {lv}: unsupported smoother {kind!r}')

            smoothers.append(sm)
            gammas.append(gamma)
            polys.append(poly_lv)

        return VerifiedGalerkinAMG(
            A0=A0,
            P_list=P_list,
            smoothers=smoothers,
            gammas=gammas,
            polys=polys,
            n_coarse_max=n_coarse_max,
            gamma_max=gamma_max,
        )
    finally:
        if close_ctx is not None:
            close_ctx.close()


def estimate_kappa_lanczos(
    A: Any,
    apply_Z: Callable[[np.ndarray], np.ndarray],
    max_iters: int = 200,
    tol: float = 1e-3,
    seed: int = 12345,
) -> tuple[float, float, float]:
    """Compute extreme eigenvalues (lmin, lmax) and kappa = lmax / lmin of Z A via full A-reorthogonalized Lanczos."""
    n = A.shape[0]
    rng = np.random.default_rng(seed)

    # Exact symmetry & positivity check on two independent Gaussian vectors
    u1, u2 = rng.standard_normal(n), rng.standard_normal(n)
    z1, z2 = apply_Z(u1), apply_Z(u2)
    if not (np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))):
        raise ValueError('Preconditioner Z produced non-finite values')
    d12 = float(np.dot(u1, z2))
    d21 = float(np.dot(u2, z1))
    sym_rel = abs(d12 - d21) / max(1e-30, abs(d12) + abs(d21))
    if sym_rel > 1e-8:
        raise ValueError(f'Preconditioner Z not symmetric (rel err {sym_rel:.2e})')
    if float(np.dot(u1, z1)) <= 0.0 or float(np.dot(u2, z2)) <= 0.0:
        raise ValueError('Preconditioner Z failed strict positivity check')

    v = rng.standard_normal(n)
    w = A @ v
    nrm_sq = float(np.dot(v, w))
    if nrm_sq <= 0.0:
        raise ValueError('A failed positivity check')
    nrm = math.sqrt(nrm_sq)
    v /= nrm
    w /= nrm

    max_k = min(int(max_iters), n)
    V = np.zeros((n, max_k + 1), dtype=np.float64)
    W = np.zeros((n, max_k + 1), dtype=np.float64)
    V[:, 0] = v
    W[:, 0] = w
    alphas = np.zeros(max_k, dtype=np.float64)
    betas = np.zeros(max_k, dtype=np.float64)

    lmin, lmax = 0.0, 0.0
    for j in range(max_k):
        z = apply_Z(W[:, j])
        if not np.all(np.isfinite(z)):
            raise ValueError(f'Non-finite Z(w) at Lanczos step {j}')
        alpha = float(np.dot(W[:, j], z))
        if alpha <= 0.0 or not math.isfinite(alpha):
            raise ValueError(f'Non-positive Rayleigh quotient {alpha:.3e} at step {j}')
        alphas[j] = alpha

        r = z - alpha * V[:, j]
        if j > 0:
            r -= betas[j - 1] * V[:, j - 1]

        # Full twice-is-enough A-reorthogonalization
        for _ in range(2):
            h = W[:, :j + 1].T @ r
            r -= V[:, :j + 1] @ h

        wr = A @ r
        beta_sq = float(np.dot(r, wr))
        if beta_sq <= 1e-28:
            m = j + 1
            T = np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1)
            evals = np.linalg.eigvalsh(T)
            lmin, lmax = float(evals[0]), float(evals[-1])
            break

        beta = math.sqrt(beta_sq)
        betas[j] = beta
        V[:, j + 1] = r / beta
        W[:, j + 1] = wr / beta

        if ((j + 1) >= 20 and (j + 1) % 10 == 0) or j == max_k - 1:
            m = j + 1
            T = np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1)
            evals, evecs = np.linalg.eigh(T)
            lmin, lmax = float(evals[0]), float(evals[-1])
            if lmin <= 0.0 or not (math.isfinite(lmin) and math.isfinite(lmax)):
                raise ValueError(f'Non-positive Ritz value {lmin:.3e} at step {j}')
            res_min = beta * abs(float(evecs[-1, 0])) / max(lmin, 1e-30)
            res_max = beta * abs(float(evecs[-1, -1])) / max(lmax, 1e-30)
            if res_min < tol and res_max < tol:
                break

    if lmin <= 0.0 or not (math.isfinite(lmin) and math.isfinite(lmax)):
        raise ValueError(f'Invalid spectrum for ZA: lmin={lmin}, lmax={lmax}')
    return lmin, lmax, lmax / lmin


def evaluate_hierarchy(
    A0: Any,
    out_npz: str | Path | dict[str, Any],
    n_coarse_max: int = N_COARSE_MAX,
    gamma_max: float | None = None,
    max_iters: int = 200,
    tol: float = 1e-3,
    lanczos_seed: int = 12345,
) -> dict[str, Any]:
    """Full strict validation + Lanczos condition-number evaluation of a candidate output.npz."""
    try:
        amg = build_and_check_hierarchy(A0, out_npz, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
        lmin, lmax, kappa = estimate_kappa_lanczos(
            amg.A_list[0], amg.apply, max_iters=max_iters, tol=tol, seed=lanczos_seed
        )
        err = log10_kappa(kappa)
        return {
            'ok': True,
            'reason': None,
            'lmin': float(lmin),
            'lmax': float(lmax),
            'kappa': float(kappa),
            'log10_kappa': float(err),
            'cycle_complexity': float(amg.cycle_complexity),
            'op_complexity': float(amg.op_complexity),
            'work_units': float(amg.work_units),
            'num_levels': int(amg.num_levels),
            'n_coarse': int(amg.n_coarse),
        }
    except Exception as exc:
        return {
            'ok': False,
            'reason': str(exc),
            'lmin': None,
            'lmax': None,
            'kappa': None,
            'log10_kappa': float(ERROR_CAP),
            'cycle_complexity': None,
            'op_complexity': None,
            'work_units': None,
            'num_levels': None,
            'n_coarse': None,
        }


def self_test_v2_compatibility() -> dict[str, Any]:
    """Self-test verifying v2-style hierarchies (V-cycle gamma=1 and W-cycle gamma=2, no 'poly' key)
    validate cleanly and match both explicit stationary polynomials and the v2 evaluator."""
    import scipy.sparse as sp

    A0 = gen_aniso_swirl_2d(seed=4242, m=32, eps=1e-4, swirl_scale=1.0, bc_mode=0)
    P_list = []
    A = A0
    while A.shape[0] > 16:
        n = A.shape[0]
        agg = np.arange(n, dtype=np.int32) // 4
        nc = int(agg.max()) + 1
        P = canonicalize_csr(sp.csr_matrix((np.ones(n), (np.arange(n, dtype=np.int32), agg)), shape=(n, nc)))
        P_list.append(P)
        A = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))

    def _pack(meta_levels: list[dict[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {
            'num_levels': np.int64(len(P_list)),
            'meta_json': np.array(json.dumps({'levels': meta_levels}, separators=(',', ':'))),
        }
        for lv, P in enumerate(P_list):
            d[f'P_{lv}_data'] = P.data
            d[f'P_{lv}_indices'] = P.indices
            d[f'P_{lv}_indptr'] = P.indptr
            d[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)
        return d

    # 1. V-cycle (gamma=1): v2 schema (no poly) vs explicit poly=[1.0]
    ev_v_omitted = evaluate_hierarchy(A0, _pack([{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 1} for _ in P_list]),
                                      n_coarse_max=24, gamma_max=14.0)
    ev_v_explicit = evaluate_hierarchy(A0, _pack([{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 1, 'poly': [1.0]} for _ in P_list]),
                                       n_coarse_max=24, gamma_max=14.0)
    assert ev_v_omitted['ok'] and ev_v_explicit['ok']
    assert abs(ev_v_omitted['kappa'] - ev_v_explicit['kappa']) <= 1e-12 * ev_v_omitted['kappa']
    assert abs(ev_v_omitted['cycle_complexity'] - ev_v_explicit['cycle_complexity']) <= 1e-12

    # 2. W-cycle (gamma=2): v2 schema (no poly) vs explicit poly=[2.0, -1.0] vs Horner path [2.0 + 1e-15, -1.0]
    ev_w_omitted = evaluate_hierarchy(A0, _pack([{'smoother': 'ssor', 'nu': 1, 'omega': 1.0, 'gamma': 2} for _ in P_list]),
                                      n_coarse_max=24, gamma_max=14.0)
    ev_w_explicit = evaluate_hierarchy(A0, _pack([{'smoother': 'ssor', 'nu': 1, 'omega': 1.0, 'gamma': 2, 'poly': [2.0, -1.0]} for _ in P_list]),
                                       n_coarse_max=24, gamma_max=14.0)
    ev_w_horner = evaluate_hierarchy(A0, _pack([{'smoother': 'ssor', 'nu': 1, 'omega': 1.0, 'gamma': 2, 'poly': [2.0 + 1e-15, -1.0]} for _ in P_list]),
                                     n_coarse_max=24, gamma_max=14.0)
    assert ev_w_omitted['ok'] and ev_w_explicit['ok'] and ev_w_horner['ok']
    assert abs(ev_w_omitted['kappa'] - ev_w_explicit['kappa']) <= 1e-12 * ev_w_omitted['kappa']
    assert abs(ev_w_omitted['kappa'] - ev_w_horner['kappa']) <= 1e-10 * ev_w_omitted['kappa']

    # 3. Genuine AMLI degree-3 Chebyshev polynomial (gamma=3 on lv=1, gamma=1 on other levels) validates
    amli3_meta = [
        {'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 3, 'poly': [6.0, -10.5, 5.5]} if lv == 1
        else {'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 1, 'poly': [1.0]}
        for lv in range(len(P_list))
    ]
    ev_amli3 = evaluate_hierarchy(A0, _pack(amli3_meta), n_coarse_max=24, gamma_max=14.0)
    assert ev_amli3['ok'], f'AMLI-3 failed: {ev_amli3["reason"]}'

    # 4. Invalid poly (length > gamma) and non-SPD poly (negative polynomial) must be rejected
    ev_bad_deg = evaluate_hierarchy(
        A0, _pack([{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 2, 'poly': [1.0, 0.0, 0.0]} for _ in P_list]),
        n_coarse_max=24, gamma_max=14.0,
    )
    assert not ev_bad_deg['ok']
    ev_bad_spd = evaluate_hierarchy(
        A0, _pack([{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 2, 'poly': [-50.0, 0.0]} for _ in P_list]),
        n_coarse_max=24, gamma_max=14.0,
    )
    assert not ev_bad_spd['ok']

    return {
        'v_kappa': ev_v_omitted['kappa'],
        'w_kappa': ev_w_omitted['kappa'],
        'w_horner_rel_diff': abs(ev_w_omitted['kappa'] - ev_w_horner['kappa']) / ev_w_omitted['kappa'],
        'amli3_kappa': ev_amli3['kappa'],
    }
