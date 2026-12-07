#!/usr/bin/env python3
"""Pre-registered r3 strong-reference sweep for hss-approximation v5 (Amsel et al. SIMAX 2026 Algorithm 2).

Evaluates the 42 pre-registered Algorithm 2 configurations from SELECTION.md (plus weak reference r1/weak)
across the 60 public v5 instances (12 samples + 48 public; data/private is never touched).

Usage: python3 sweep.py [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tasks/hss-approximation/versions/v5/generation'))
from hss_core import ERROR_CAP, FAMILIES, HSSFactors, expand_hss, log10_excess, make_matrix  # noqa: E402


# ---------------------------------------------------------------------------
# Pure Amsel et al. (SIMAX 2026) Algorithm 2 (+ Alg 1 recompression if r > k)
# ---------------------------------------------------------------------------

def nullspace_basis(M: np.ndarray) -> np.ndarray:
    r, s = M.shape
    if s <= r:
        return np.zeros((s, 0), dtype=np.float64)
    _, _, vt = np.linalg.svd(M, full_matrices=True)
    return vt[r:, :].T


def svd_basis(M: np.ndarray, r: int) -> np.ndarray:
    m, n = M.shape
    if r >= m:
        return np.eye(m, dtype=np.float64)
    if n == 0:
        return np.eye(m, r, dtype=np.float64)
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    if U.shape[1] >= r:
        return U[:, :r]
    Q_full, _ = np.linalg.qr(np.hstack([U, np.eye(m, dtype=np.float64)]))
    return Q_full[:, :r]


def pinv_block(M: np.ndarray, pinv_mode: str) -> np.ndarray:
    if pinv_mode == 'exact':
        return np.linalg.pinv(M, rcond=1e-12)
    if pinv_mode == 'rcond_1e-2':
        return np.linalg.pinv(M, rcond=1e-2)
    if pinv_mode.startswith('ridge_'):
        lam = float(pinv_mode.split('_', 1)[1])
        m, s = M.shape
        G = M @ M.T + (lam * max(s, 1)) * np.eye(m, dtype=np.float64)
        return M.T @ np.linalg.inv(G)
    raise ValueError(f'unknown pinv_mode {pinv_mode!r}')


def expand_hss_gen(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    D_map: dict[int, np.ndarray], D0: np.ndarray,
) -> np.ndarray:
    B = D0.copy()
    for ell in range(1, L + 1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        B4 = B.reshape(nb, r, nb, r)
        tmp = np.einsum('iap,ipjq->iajq', U_map[ell], B4, optimize=True)
        B_next = np.einsum('iajq,jbq->iajb', tmp, V_map[ell], optimize=True).reshape(nb * m, nb * m)
        idx = np.arange(nb)
        B_next.reshape(nb, m, nb, m)[idx, :, idx, :] += D_map[ell]
        B = B_next
    return B


def recompress_alg1(
    B: np.ndarray, L: int, k: int,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Exact bottom-up truncated-SVD HSS compression (Amsel et al. SIMAX 2026 Algorithm 1)."""
    A_cur = B.copy()
    U_map, V_map, D_map = {}, {}, {}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        n = nb * 2 * k
        U_ell = np.zeros((nb, 2 * k, k), dtype=np.float64)
        V_ell = np.zeros((nb, 2 * k, k), dtype=np.float64)
        D_ell = np.zeros((nb, 2 * k, 2 * k), dtype=np.float64)
        blocks = A_cur.reshape(nb, 2 * k, nb, 2 * k)
        for i in range(nb):
            D_ell[i] = blocks[i, :, i, :]
            row_blks = np.concatenate([blocks[i, :, :i, :], blocks[i, :, i + 1:, :]], axis=1).reshape(2 * k, n - 2 * k)
            U_i, _, _ = np.linalg.svd(row_blks, full_matrices=False)
            U_ell[i] = U_i[:, :k]
            col_blks = np.concatenate([blocks[:i, :, i, :], blocks[i + 1:, :, i, :]], axis=0).reshape(n - 2 * k, 2 * k)
            _, _, Vt_i = np.linalg.svd(col_blks, full_matrices=False)
            V_ell[i] = Vt_i[:k, :].T
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        idx = np.arange(nb)
        A_off = blocks.copy()
        A_off[idx, :, idx, :] = 0.0
        tmp = np.einsum('iak,iajb->ikjb', U_ell, A_off, optimize=True)
        A_cur = np.einsum('ikjb,jbl->ikjl', tmp, V_ell, optimize=True).reshape(nb * k, nb * k)
    return A_cur, U_map, V_map, D_map


def _target_width(s_target_tag: str, k: int) -> int:
    if s_target_tag == '3k+2':
        return 3 * k + 2
    if s_target_tag == '4k':
        return 4 * k
    if s_target_tag == '5k':
        return 5 * k
    if s_target_tag == '6k':
        return 6 * k
    raise ValueError(s_target_tag)


def _allocate_refresh_widths(per_side: int, R: int, level_weight: str, min_w: int) -> list[int]:
    if R == 1:
        return [per_side]
    if level_weight == 'uniform':
        base = per_side // R
        extra = per_side - base * R
        return [base + (1 if j < extra else 0) for j in range(R)]
    if level_weight == 'fine_heavy':
        floor_w = min(min_w, per_side // R)
        rem = per_side - floor_w * R
        weights = [1.4 ** (R - 1 - j) for j in range(R)]
        wsum = sum(weights)
        adds = [int(math.floor(rem * w / wsum)) for w in weights]
        leftover = rem - sum(adds)
        for j in range(leftover):
            adds[j] += 1
        return [floor_w + a for a in adds]
    raise ValueError(level_weight)


def solve_alg2(
    A: np.ndarray, L: int, k: int, budget: int, cfg: dict, seed_offset: int = 0,
) -> tuple[HSSFactors, int]:
    """Run one Amsel et al. (SIMAX 2026) Algorithm 2 configuration on matrix A via exact matvec/rmatvec budget."""
    N = A.shape[0]
    rng = np.random.default_rng(20261207 + N * 17 + k * 13 + budget + seed_offset * 100003)
    used = 0

    def mv(X: np.ndarray) -> np.ndarray:
        nonlocal used
        used += X.shape[1]
        assert used <= budget, f'budget exceeded: {used} > {budget}'
        return A @ X

    def rmv(X: np.ndarray) -> np.ndarray:
        nonlocal used
        used += X.shape[1]
        assert used <= budget, f'budget exceeded: {used} > {budget}'
        return A.T @ X

    s_target = _target_width(cfg['s_target'], k)
    level_weight = cfg['level_weight']
    pinv_mode = cfg['pinv_mode']
    d0_mode = cfg.get('d0_mode', 'sketch')
    diag_sketch = cfg.get('diag_sketch', 'shared')
    oversamp = cfg.get('oversamp', 'none')

    # Reserve 2k matvecs for exact D0 = A^(1) I_{2k} (Algorithm 2 line 24) when requested and feasible
    d0_exact = (d0_mode == 'exact') and (budget - 2 * k >= 2 * (3 * k + 2))
    q_levels = budget - (2 * k if d0_exact else 0)
    per_side = q_levels // 2

    # Choose R refreshed levels evenly partitioning {L, ..., 1}
    R = max(1, min(L, per_side // s_target))
    refresh_list = sorted({L - (j * L) // R for j in range(R)}, reverse=True)
    R = len(refresh_list)
    widths = _allocate_refresh_widths(per_side, R, level_weight, min_w=3 * k + 2)
    s_for = dict(zip(refresh_list, widths))

    # Internal oversampling rank r (only when every refreshed level has s >= 3r + 2)
    r = k
    if oversamp == 'half' and not d0_exact and diag_sketch == 'shared':
        cand_r = min(k + (k + 1) // 2, 2 * k - 1)
        if cand_r > k and min(widths) >= 3 * cand_r + 2:
            r = cand_r

    U_map: dict[int, np.ndarray] = {}
    V_map: dict[int, np.ndarray] = {}
    D_map: dict[int, np.ndarray] = {}

    def apply_level(ell_cur: int, X: np.ndarray, transpose: bool) -> np.ndarray:
        """Exact recursion eq (4.3) of Amsel et al. to apply A^{(ell_cur+1)} (or transpose) via 1 matvec with A."""
        xs = {ell_cur + 1: X}
        cols = X.shape[1]
        for lv in range(ell_cur + 1, L + 1):
            nb = 1 << lv
            m_lv = 2 * k if lv == L else 2 * r
            W = U_map[lv] if transpose else V_map[lv]
            xs[lv + 1] = np.einsum('iar,irc->iac', W, xs[lv].reshape(nb, r, cols), optimize=True).reshape(nb * m_lv, cols)
        Y = rmv(xs[L + 1]) if transpose else mv(xs[L + 1])
        for lv in range(L, ell_cur, -1):
            nb = 1 << lv
            m_lv = 2 * k if lv == L else 2 * r
            Y_b = Y.reshape(nb, m_lv, cols)
            X_b = xs[lv + 1].reshape(nb, m_lv, cols)
            D_lv = np.swapaxes(D_map[lv], -1, -2) if transpose else D_map[lv]
            W_out = V_map[lv] if transpose else U_map[lv]
            Y_sub = Y_b - np.einsum('iab,ibc->iac', D_lv, X_b, optimize=True)
            Y = np.einsum('iar,iac->irc', W_out, Y_sub, optimize=True).reshape(nb * r, cols)
        return Y

    Om_c = Ps_c = Y_c = Z_c = None
    Om_d = Ps_d = Y_d = Z_d = None

    for ell in range(L, 0, -1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        n_cur = nb * m
        if ell in s_for:
            s_tot = s_for[ell]
            if diag_sketch == 'split' and s_tot >= m + (m + 2) + r:
                s_diag = max(m + 2, s_tot // 3)
                s_bas = s_tot - s_diag
                Om_c = rng.standard_normal((n_cur, s_bas))
                Ps_c = rng.standard_normal((n_cur, s_bas))
                Y_c = apply_level(ell, Om_c, transpose=False)
                Z_c = apply_level(ell, Ps_c, transpose=True)
                Om_d = rng.standard_normal((n_cur, s_diag))
                Ps_d = rng.standard_normal((n_cur, s_diag))
                Y_d = apply_level(ell, Om_d, transpose=False)
                Z_d = apply_level(ell, Ps_d, transpose=True)
            else:
                Om_c = rng.standard_normal((n_cur, s_tot))
                Ps_c = rng.standard_normal((n_cur, s_tot))
                Y_c = apply_level(ell, Om_c, transpose=False)
                Z_c = apply_level(ell, Ps_c, transpose=True)
                Om_d, Ps_d, Y_d, Z_d = Om_c, Ps_c, Y_c, Z_c

        U_ell = np.zeros((nb, m, r), dtype=np.float64)
        V_ell = np.zeros((nb, m, r), dtype=np.float64)
        D_ell = np.zeros((nb, m, m), dtype=np.float64)
        for i in range(nb):
            a0, a1 = i * m, (i + 1) * m
            P_i = nullspace_basis(Om_c[a0:a1])
            Q_i = nullspace_basis(Ps_c[a0:a1])
            U_i = svd_basis(Y_c[a0:a1] @ P_i, r)
            V_i = svd_basis(Z_c[a0:a1] @ Q_i, r)
            U_ell[i], V_ell[i] = U_i, V_i
            proj_u = np.eye(m) - U_i @ U_i.T
            proj_v = np.eye(m) - V_i @ V_i.T
            t1 = proj_u @ (Y_d[a0:a1] @ pinv_block(Om_d[a0:a1], pinv_mode))
            t2 = (U_i @ U_i.T) @ (proj_v @ (Z_d[a0:a1] @ pinv_block(Ps_d[a0:a1], pinv_mode))).T
            D_ell[i] = t1 + t2
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        # Propagate sketch via Amsel §4.4 eq (4.5) when next level is not refreshed (or for sketched D0)
        need_prop = (ell > 1 and (ell - 1) not in s_for) or (ell == 1 and not d0_exact)
        if need_prop:
            s_cur = Om_c.shape[1]
            Om_b = Om_c.reshape(nb, m, s_cur)
            Ps_b = Ps_c.reshape(nb, m, s_cur)
            Y_b = Y_c.reshape(nb, m, s_cur)
            Z_b = Z_c.reshape(nb, m, s_cur)
            Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Y_c = np.einsum('iar,iac->irc', U_ell, Y_sub, optimize=True).reshape(nb * r, s_cur)
            Z_c = np.einsum('iar,iac->irc', V_ell, Z_sub, optimize=True).reshape(nb * r, s_cur)
            Om_c = np.einsum('iar,iac->irc', V_ell, Om_b, optimize=True).reshape(nb * r, s_cur)
            Ps_c = np.einsum('iar,iac->irc', U_ell, Ps_b, optimize=True).reshape(nb * r, s_cur)
            Om_d, Ps_d, Y_d, Z_d = Om_c, Ps_c, Y_c, Z_c

    if d0_exact:
        D0 = apply_level(0, np.eye(2 * r, dtype=np.float64), transpose=False)
    else:
        D0 = 0.5 * (Y_c @ pinv_block(Om_c, pinv_mode) + (Z_c @ pinv_block(Ps_c, pinv_mode)).T)

    if r > k:
        B_r = expand_hss_gen(L, k, r, U_map, V_map, D_map, D0)
        D0, U_map, V_map, D_map = recompress_alg1(B_r, L, k)

    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map), used


def solve_weak(A: np.ndarray, L: int, k: int, budget: int) -> tuple[HSSFactors, int]:
    """Exact mirror of references/r1/weak/solve.py."""
    N = A.shape[0]
    rng = np.random.default_rng(12345 + N * 31 + k * 7 + budget)
    s_lr = max(k, min(2 * k, budget // 3))
    Y = A @ rng.standard_normal((N, s_lr))
    Q, _ = np.linalg.qr(Y, mode='reduced')
    Q = Q[:, :k]
    Z = A.T @ Q
    used = s_lr + k
    Q_cur, Z_cur = Q.copy(), Z.copy()
    U_map, V_map, D_map = {}, {}, {}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        Q_next = np.zeros((nb * k, k))
        Z_next = np.zeros((nb * k, k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            U_ell[i], Q_next[i * k:(i + 1) * k] = np.linalg.qr(Q_cur[a0:a1], mode='reduced')
            V_ell[i], Z_next[i * k:(i + 1) * k] = np.linalg.qr(Z_cur[a0:a1], mode='reduced')
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        Q_cur, Z_cur = Q_next, Z_next
    D0 = Q_cur @ Z_cur.T
    rem = budget - used
    if rem >= 2 * k + 1:
        s_d = min(rem, 3 * k)
        Om_d = rng.standard_normal((N, s_d))
        Y_d = A @ Om_d - Q @ (Z.T @ Om_d)
        used += s_d
        for i in range(1 << L):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            D_map[L][i] = Y_d[a0:a1] @ np.linalg.pinv(Om_d[a0:a1])
    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map), used


def build_grid() -> list[dict]:
    """Build the exact 42 pre-registered Algorithm 2 configurations from SELECTION.md Section 2 (+ weak)."""
    grid: list[dict] = [{'id': 'B0_weak', 'kind': 'weak'}]

    # 1. Core block (24)
    for st in ('3k+2', '4k', '5k', '6k'):
        for lw in ('uniform', 'fine_heavy'):
            for pm in ('exact', 'ridge_1e-2', 'ridge_5e-2'):
                cid = f'A2_{st}_{lw[:4]}_{pm}'
                grid.append({
                    'id': cid, 'kind': 'alg2',
                    's_target': st, 'level_weight': lw, 'pinv_mode': pm,
                    'd0_mode': 'sketch', 'diag_sketch': 'shared', 'oversamp': 'none',
                })

    # 2. rcond_1e-2 stability variants (4)
    for st in ('4k', '5k'):
        for lw in ('uniform', 'fine_heavy'):
            cid = f'A2_{st}_{lw[:4]}_rcond1e-2'
            grid.append({
                'id': cid, 'kind': 'alg2',
                's_target': st, 'level_weight': lw, 'pinv_mode': 'rcond_1e-2',
                'd0_mode': 'sketch', 'diag_sketch': 'shared', 'oversamp': 'none',
            })

    # 3. Exact D0 = A^(1) I_{2k} (4)
    for st in ('4k', '5k'):
        for lw in ('uniform', 'fine_heavy'):
            cid = f'A2_{st}_{lw[:4]}_d0exact'
            grid.append({
                'id': cid, 'kind': 'alg2',
                's_target': st, 'level_weight': lw, 'pinv_mode': 'exact',
                'd0_mode': 'exact', 'diag_sketch': 'shared', 'oversamp': 'none',
            })

    # 4. Separate independent diagonal sketch (4)
    for st in ('3k+2', '4k'):
        for lw in ('uniform', 'fine_heavy'):
            cid = f'A2_{st}_{lw[:4]}_splitdiag'
            grid.append({
                'id': cid, 'kind': 'alg2',
                's_target': st, 'level_weight': lw, 'pinv_mode': 'exact',
                'd0_mode': 'sketch', 'diag_sketch': 'split', 'oversamp': 'none',
            })

    # 5. Internal oversampling + Amsel Alg 1 recompression (6)
    for st in ('5k', '6k'):
        for lw in ('uniform', 'fine_heavy'):
            cid = f'A2_{st}_{lw[:4]}_os_exact'
            grid.append({
                'id': cid, 'kind': 'alg2',
                's_target': st, 'level_weight': lw, 'pinv_mode': 'exact',
                'd0_mode': 'sketch', 'diag_sketch': 'shared', 'oversamp': 'half',
            })
    for st in ('5k', '6k'):
        cid = f'A2_{st}_fine_os_ridge1e-2'
        grid.append({
            'id': cid, 'kind': 'alg2',
            's_target': st, 'level_weight': 'fine_heavy', 'pinv_mode': 'ridge_1e-2',
            'd0_mode': 'sketch', 'diag_sketch': 'shared', 'oversamp': 'half',
        })

    assert len(grid) == 43, f'expected 42 candidates + 1 weak = 43, got {len(grid)}'
    return grid


# Global cache in worker processes
_MATS: list[tuple[dict, np.ndarray]] = []


def _init_worker(specs: list[dict]) -> None:
    global _MATS
    _MATS = [(sp, make_matrix(sp)) for sp in specs]


def _aggregate(rows: list[dict]) -> dict:
    by_fr: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fr[r['family']][r['regime']].append(float(r['log10_excess']))
    fams = {}
    for fam in sorted(by_fr):
        regs = {reg: float(np.mean(vs)) for reg, vs in sorted(by_fr[fam].items())}
        fams[fam] = {'mean': float(np.mean(list(regs.values()))), 'regimes': regs}
    raw = float(np.mean([v['mean'] for v in fams.values()]))
    tight = float(np.mean([v['regimes']['tight'] for v in fams.values() if 'tight' in v['regimes']]))
    mod = float(np.mean([v['regimes']['moderate'] for v in fams.values() if 'moderate' in v['regimes']]))
    return {'raw': raw, 'tight': tight, 'moderate': mod, 'families': fams}


def _eval_cfg(cfg: dict) -> dict:
    rows = []
    failures = 0
    max_case_s = 0.0
    for sp, A in _MATS:
        L, k, Q, lb = int(sp['L']), int(sp['k']), int(sp['budget']), float(sp['lb_frob2'])
        t0 = time.perf_counter()
        try:
            if cfg['kind'] == 'weak':
                fac, used = solve_weak(A, L, k, Q)
            else:
                fac, used = solve_alg2(A, L, k, Q, cfg, seed_offset=0)
            dt = time.perf_counter() - t0
            B = expand_hss(fac)
            err = float(np.sum((A - B) ** 2))
            le = log10_excess(err, lb, cap=ERROR_CAP)
            ok = math.isfinite(err) and used <= Q
            if not ok:
                failures += 1
                le = ERROR_CAP
        except Exception:
            dt = time.perf_counter() - t0
            failures += 1
            le = ERROR_CAP
            used = 0
            ok = False
        max_case_s = max(max_case_s, dt)
        rows.append({
            'id': sp['id'], 'split': sp['split'], 'family': sp['family'], 'regime': sp['regime'],
            'ok': ok, 'queried': used, 'wall_s': round(dt, 4), 'log10_excess': le,
        })

    agg_all = _aggregate(rows)
    agg_sam = _aggregate([r for r in rows if r['split'] == 'samples'])
    agg_pub = _aggregate([r for r in rows if r['split'] == 'public'])
    return {
        'id': cfg['id'], 'cfg': cfg,
        'E_60': agg_all['raw'], 'E_sam12': agg_sam['raw'], 'E_pub48': agg_pub['raw'],
        'tight': agg_all['tight'], 'moderate': agg_all['moderate'],
        'families': agg_all['families'],
        'failures': failures, 'max_case_s': round(max_case_s, 3),
        # Archived so a later reader can pair the winner against a rival case by case.
        # Without this the selection's 1e-4 tie threshold cannot be checked against the
        # roughly 0.03 spread the comparison actually has.
        'rows': rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()

    data_dir = ROOT / 'tasks/hss-approximation/versions/v5/data'
    specs = (
        json.loads((data_dir / 'samples/instances.json').read_text())['instances']
        + json.loads((data_dir / 'public/instances.json').read_text())['instances']
    )
    assert len(specs) == 60, len(specs)

    grid = build_grid()
    workers = max(1, min(args.workers, 2))
    t0 = time.perf_counter()
    print(f'Sweeping {len(grid)} configs (42 Amsel26 Alg2 candidates + weak) '
          f'across 60 v5 public instances ({workers} workers)...', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(specs,)) as pool:
        for idx, res in enumerate(pool.map(_eval_cfg, grid), 1):
            results.append(res)
            print(f"[{idx:2d}/{len(grid)}] {res['id']:30s} | E60={res['E_60']:.4f} "
                  f"(tight={res['tight']:.4f}, mod={res['moderate']:.4f}, pub48={res['E_pub48']:.4f}) "
                  f"| fail={res['failures']} max={res['max_case_s']:.2f}s", flush=True)

    weak = next(r for r in results if r['id'] == 'B0_weak')
    cands = [r for r in results if r['id'] != 'B0_weak']
    valid = [r for r in cands if r['failures'] == 0 and r['max_case_s'] <= 15.0]

    # Pre-registered tie-break (SELECTION.md section 3)
    pm_rank = {'exact': 0, 'rcond_1e-2': 1, 'ridge_1e-2': 2, 'ridge_5e-2': 3}
    st_rank = {'5k': 0, '4k': 1, '6k': 2, '3k+2': 3}

    def tie_key(r):
        c = r['cfg']
        return (
            0 if c['oversamp'] == 'none' else 1,
            pm_rank.get(c['pinv_mode'], 9),
            0 if c['level_weight'] == 'uniform' else 1,
            st_rank.get(c['s_target'], 9),
            r['id'],
        )

    ranked = sorted(valid, key=lambda r: r['E_60'])
    best_e = ranked[0]['E_60'] if ranked else float('inf')
    winner = sorted([r for r in ranked if r['E_60'] - best_e < 1e-4], key=tie_key)[0] if ranked else None

    print(f'\nDone in {time.perf_counter() - t0:.1f}s.')
    print(f"Weak (0 pt): E_60={weak['E_60']:.4f} (sam12={weak['E_sam12']:.4f}, pub48={weak['E_pub48']:.4f})")
    print(f'Valid candidates: {len(valid)}/{len(cands)}')
    print('\nTop 10:')
    for i, r in enumerate(ranked[:10], 1):
        print(f"  {i:2d}. E_60={r['E_60']:.4f} (sam12={r['E_sam12']:.4f}, pub48={r['E_pub48']:.4f}, "
              f"tight={r['tight']:.4f}, mod={r['moderate']:.4f}, max={r['max_case_s']:.2f}s) | {r['id']}")

    # 3-seed variance check on the winner (informational; does not alter selection)
    winner_3seed = None
    if winner:
        print(f"\nSelected by pre-registered rule: {winner['id']}  E_60={winner['E_60']:.4f}")
        print('  per family: ' + '  '.join(f"{f}={winner['families'][f]['mean']:.3f}" for f in FAMILIES))
        mats = [(sp, make_matrix(sp)) for sp in specs]
        seed_es = []
        for so in (0, 1, 2):
            r_so = []
            for sp, A in mats:
                fac, _ = solve_alg2(A, int(sp['L']), int(sp['k']), int(sp['budget']), winner['cfg'], seed_offset=so)
                err = float(np.sum((A - expand_hss(fac)) ** 2))
                r_so.append({'family': sp['family'], 'regime': sp['regime'],
                             'log10_excess': log10_excess(err, float(sp['lb_frob2']), cap=ERROR_CAP)})
            seed_es.append(_aggregate(r_so)['raw'])
        winner_3seed = {'seeds': seed_es, 'mean': float(np.mean(seed_es)), 'std': float(np.std(seed_es))}
        print(f"  3-seed stability check: {[round(x, 4) for x in seed_es]} mean={winner_3seed['mean']:.4f} std={winner_3seed['std']:.4f}")

    out = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out.write_text(json.dumps({
        'meta': {
            'task': 'hss-approximation-v5',
            'selection_doc': 'tasks/hss-approximation/references/r3/SELECTION.md',
            'reference_paper': 'Amsel, Chen, Duman Keles, Halikias, Musco, Musco & Persson, SIMAX 47(2) (2026) 586-621 (Algorithm 2 & Theorem 13)',
            'n_instances': len(specs), 'n_candidates': len(cands), 'n_valid': len(valid),
            'error_cap': ERROR_CAP, 'wall_s': round(time.perf_counter() - t0, 2),
        },
        'weak': weak, 'winner': winner, 'winner_3seed': winner_3seed, 'ranked': ranked,
    }, indent=1) + '\n')
    print(f'Saved {out}', flush=True)


if __name__ == '__main__':
    main()
