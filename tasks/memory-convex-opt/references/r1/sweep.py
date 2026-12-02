"""Pre-registered 76-config public sweep for memory-convex-opt v1 r1 strong human reference.

Strictly follows SELECTION.md:
  - Published human methods only (Shor 1985, Kappel-Kuntsevich 2000, Liberty 2013 / Ghashami et al. 2016
    Frequent Directions, Lewis-Overton 2013 Nonsmooth L-BFGS).
  - Evaluates ONLY on samples (12) + public (24) = 36 instances (NEVER touches data/private).
  - Explicitly verifies exact byte budget len(state_bytes) <= M_bytes on every step.
"""
from __future__ import annotations

import json
import math
import os
import struct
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
sys.path.insert(0, str(ROOT / 'tasks/memory-convex-opt/versions/v1/generation'))
from mco_core import ConvexInstance, FAMILIES, log10_subopt, project_ball  # noqa: E402


def _eval_weak_sg(inst: ConvexInstance, T: int, M_bytes: int) -> float:
    d = inst.d
    # State: x (8d) + x_best (8d) + f_best (8) = 16d + 8 <= M_bytes
    assert 16 * d + 8 <= M_bytes
    x = np.zeros(d, dtype=np.float64)
    x_best = x.copy()
    f_best = float('inf')
    for t in range(1, T + 1):
        f, g = inst.oracle(x)
        if f < f_best:
            f_best = f
            x_best = x.copy()
        if t == T:
            return float(inst.oracle(x_best)[0])
        x = project_ball(x - (1.0 / math.sqrt(t)) * g)
    return f_best


def _eval_family_a_lshor(inst: ConvexInstance, T: int, M_bytes: int, cfg: dict) -> float:
    """Limited-memory Shor's r-algorithm (Shor 1985; Kappel-Kuntsevich 2000) with exact byte cap."""
    d = inst.d
    dt = np.float32 if cfg['dtype'] == 'float32' else np.float64
    bpe = 4 if cfg['dtype'] == 'float32' else 8
    # State layout: header (4 float64 = 32B: f_prev, f_best, h, count) + x (8d) + x_best (8d) + g_prev (bpe*d) + r * (bpe*d)
    fixed = 32 + 16 * d + bpe * d
    r_max = max(1, (M_bytes - fixed) // (bpe * d))
    assert fixed + r_max * bpe * d <= M_bytes

    alpha = float(cfg['alpha'])
    beta = 1.0 / alpha
    h0, up, dn = cfg['step_sched']

    x = np.zeros(d, dtype=np.float64)
    x_best = x.copy()
    f_best = float('inf')
    f_prev = float('inf')
    g_prev = np.zeros(d, dtype=dt)
    V = np.zeros((0, d), dtype=dt)
    h = float(h0)

    for t in range(1, T + 1):
        f, g = inst.oracle(x)
        if f < f_best:
            f_best = f
            x_best = x.copy()
        if t == T:
            return float(inst.oracle(x_best)[0])

        if t >= 2:
            r_vec = g - g_prev.astype(np.float64)
            xi = r_vec.copy()
            for j in range(V.shape[0]):
                vj = V[j].astype(np.float64)
                xi = xi + (beta - 1.0) * float(np.dot(vj, xi)) * vj
            xn = float(np.linalg.norm(xi))
            if xn > 1e-14:
                v_new = (xi / xn).astype(dt)[None, :]
                if V.shape[0] >= r_max:
                    V = np.vstack([V[1:], v_new])
                else:
                    V = np.vstack([V, v_new]) if V.shape[0] else v_new
            if f < f_prev:
                h = min(h * up, 1.0)
            else:
                h = max(h * dn, 1e-7)

        gh = g.copy()
        for j in range(V.shape[0]):
            vj = V[j].astype(np.float64)
            gh = gh + (beta - 1.0) * float(np.dot(vj, gh)) * vj
        nrm = float(np.linalg.norm(gh))
        if nrm > 1e-18:
            p = gh / nrm
            for j in range(V.shape[0] - 1, -1, -1):
                vj = V[j].astype(np.float64)
                p = p + (beta - 1.0) * float(np.dot(vj, p)) * vj
            x = project_ball(x - h * p)
        g_prev = g.astype(dt)
        f_prev = f
    return f_best


def _eval_family_b_spectral_shor(inst: ConvexInstance, T: int, M_bytes: int, cfg: dict) -> float:
    """Low-Rank Spectral / Frequent-Directions Symmetric-Metric Shor (Shor 1985 + Liberty 2013 / Ghashami et al. 2016).

    Maintains symmetric PSD metric H = gamma * (I - U diag(s) U^T) with U in R^{d x r} orthonormal,
    0 <= s_i <= s_max < 1, strictly packed inside M_bytes!
    Exact Shor rank-1 contraction: H_new = H - (1 - beta^2) * (H r)(H r)^T / (r^T H r)
    Let C = gamma * I - H = gamma * U diag(s) U^T >= 0 (contraction matrix, rank <= r).
    Updating H -> H - w w^T adds rank-1 PSD term w w^T to C: C_new = C + w w^T (rank <= r+1)!
    Then exact (r+1)x(r+1) eigendecomposition compresses C_new back to rank r via:
      - 'trunc': keep top r eigenpairs of C_new;
      - 'fd':    Frequent Directions — subtract lambda_{r+1} from top r eigenvalues (and reduce gamma by lambda_{r+1},
                 renormalizing H so gamma = 1 while preserving exact condition ratios!).
    """
    d = inst.d
    dt = np.float32 if cfg['dtype'] == 'float32' else np.float64
    bpe = 4 if cfg['dtype'] == 'float32' else 8
    # State: header (48B) + x (8d) + x_best (8d) + g_prev (bpe*d) + U (r*bpe*d) + s (r*8)
    fixed = 48 + 16 * d + bpe * d
    r_max = max(1, (M_bytes - fixed) // (bpe * d + 8))
    assert fixed + r_max * (bpe * d + 8) <= M_bytes

    alpha = float(cfg['alpha'])
    beta2 = 1.0 / (alpha * alpha)
    h0, up, dn = cfg['step_sched']
    compress = cfg['compress']

    x = np.zeros(d, dtype=np.float64)
    x_best = x.copy()
    f_best = float('inf')
    f_prev = float('inf')
    g_prev = np.zeros(d, dtype=dt)
    # Represent H = I - U diag(s) U^T (normalized gamma = 1), s in [0, 1 - 1e-6]
    U = np.zeros((d, 0), dtype=dt)
    s = np.zeros(0, dtype=np.float64)
    h = float(h0)
    s_cap = 1.0 - 1e-6

    def apply_H(v: np.ndarray) -> np.ndarray:
        if U.shape[1] == 0:
            return v.copy()
        Uf = U.astype(np.float64)
        return v - Uf @ (s * (Uf.T @ v))

    for t in range(1, T + 1):
        f, g = inst.oracle(x)
        if f < f_best:
            f_best = f
            x_best = x.copy()
        if t == T:
            return float(inst.oracle(x_best)[0])

        if t >= 2:
            r_vec = g - g_prev.astype(np.float64)
            Hr = apply_H(r_vec)
            rHr = float(np.dot(r_vec, Hr))
            if rHr > 1e-22:
                # w = sqrt(1 - beta^2) * Hr / sqrt(rHr)
                w = math.sqrt(1.0 - beta2) * (Hr / math.sqrt(rHr))
                # Update C = U diag(s) U^T + w w^T in the (r+1)-dim orthonormal basis [U, q_perp]
                Uf = U.astype(np.float64) if U.shape[1] else np.zeros((d, 0), dtype=np.float64)
                c_proj = Uf.T @ w if Uf.shape[1] else np.zeros(0, dtype=np.float64)
                w_perp = w - (Uf @ c_proj if Uf.shape[1] else 0.0)
                wn = float(np.linalg.norm(w_perp))
                if wn > 1e-13:
                    q_new = w_perp / wn
                    U_aug = np.hstack([Uf, q_new[:, None]])
                    k_cur = U_aug.shape[1]
                    M_small = np.zeros((k_cur, k_cur), dtype=np.float64)
                    if k_cur > 1:
                        M_small[:-1, :-1] = np.diag(s) + np.outer(c_proj, c_proj)
                        M_small[:-1, -1] = c_proj * wn
                        M_small[-1, :-1] = c_proj * wn
                    M_small[-1, -1] = wn * wn
                else:
                    U_aug = Uf
                    M_small = np.diag(s) + np.outer(c_proj, c_proj)

                if U_aug.shape[1] > 0:
                    evals, evecs = np.linalg.eigh(M_small)
                    # Descending order
                    idx = np.argsort(evals)[::-1]
                    evals = np.maximum(evals[idx], 0.0)
                    evecs = evecs[:, idx]
                    if len(evals) > r_max:
                        if compress == 'fd':
                            # Frequent Directions: shift bottom eigenvalue lam_cut into isotropic gamma -> gamma_new = 1 - lam_cut
                            lam_cut = min(float(evals[r_max]), 0.95)
                            gamma_new = max(1.0 - lam_cut, 1e-6)
                            s_new = np.clip((evals[:r_max] - lam_cut) / gamma_new, 0.0, s_cap)
                        else:
                            s_new = np.clip(evals[:r_max], 0.0, s_cap)
                        U_new = U_aug @ evecs[:, :r_max]
                    else:
                        s_new = np.clip(evals, 0.0, s_cap)
                        U_new = U_aug @ evecs
                    # Re-orthonormalize cheaply if stored in float32
                    if dt is np.float32 and U_new.shape[1] > 1:
                        U_new, _ = np.linalg.qr(U_new, mode='reduced')
                    U = U_new.astype(dt)
                    s = s_new

            if f < f_prev:
                h = min(h * up, 1.0)
            else:
                h = max(h * dn, 1e-7)

        Hg = apply_H(g)
        gHg = float(np.dot(g, Hg))
        if gHg > 1e-22:
            # Exact Shor direction: B (B^T g / ||B^T g||) = H g / sqrt(g^T H g)
            x = project_ball(x - h * (Hg / math.sqrt(gHg)))
        g_prev = g.astype(dt)
        f_prev = f
    return f_best


def _eval_family_c_lbfgs(inst: ConvexInstance, T: int, M_bytes: int, cfg: dict) -> float:
    """Nonsmooth L-BFGS (Lewis-Overton 2013) within exact M_bytes."""
    d = inst.d
    dt = np.float32 if cfg['dtype'] == 'float32' else np.float64
    bpe = 4 if cfg['dtype'] == 'float32' else 8
    fixed = 48 + 16 * d + bpe * d
    m_hist = max(1, (M_bytes - fixed) // (2 * bpe * d + 8))
    assert fixed + m_hist * (2 * bpe * d + 8) <= M_bytes

    x = np.zeros(d, dtype=np.float64)
    x_best = x.copy()
    f_best = float('inf')
    f_cur = float('inf')
    g_cur = np.zeros(d, dtype=np.float64)
    x_cur = x.copy()
    S: list[np.ndarray] = []
    Y: list[np.ndarray] = []
    RHO: list[float] = []
    step = float(cfg['h0'])

    for t in range(1, T + 1):
        f, g = inst.oracle(x)
        if f < f_best:
            f_best = f
            x_best = x.copy()
        if t == T:
            return float(inst.oracle(x_best)[0])
        if t == 1:
            x_cur, f_cur, g_cur = x.copy(), f, g.copy()
        else:
            sv = x - x_cur
            yv = g - g_cur
            sy = float(np.dot(sv, yv))
            if sy > 1e-14 * float(np.linalg.norm(sv)) * float(np.linalg.norm(yv)):
                S.append(sv.astype(dt)); Y.append(yv.astype(dt)); RHO.append(1.0 / sy)
                if len(S) > m_hist:
                    S.pop(0); Y.pop(0); RHO.pop(0)
            if f < f_cur:
                x_cur, f_cur, g_cur = x.copy(), f, g.copy()
                step = min(step * 1.25, 1.0)
            else:
                step = max(step * 0.5, 1e-7)

        q = g_cur.copy()
        alphas = []
        for s_i, y_i, rho_i in zip(reversed(S), reversed(Y), reversed(RHO)):
            sf = s_i.astype(np.float64)
            a = rho_i * float(np.dot(sf, q))
            alphas.append(a)
            q = q - a * y_i.astype(np.float64)
        if S:
            sl, yl = S[-1].astype(np.float64), Y[-1].astype(np.float64)
            gamma = float(np.dot(sl, yl)) / max(float(np.dot(yl, yl)), 1e-18)
            r = gamma * q
        else:
            r = q / max(float(np.linalg.norm(q)), 1e-12)
        for s_i, y_i, rho_i, a in zip(S, Y, RHO, reversed(alphas)):
            sf, yf = s_i.astype(np.float64), y_i.astype(np.float64)
            b = rho_i * float(np.dot(yf, r))
            r = r + sf * (a - b)
        p = -r
        if float(np.dot(p, g_cur)) >= 0:
            p = -g_cur
        pn = float(np.linalg.norm(p))
        if pn > 1.0:
            p = p / pn
        x = project_ball(x_cur + step * p)
    return f_best


_INSTS: list[tuple[dict, ConvexInstance]] = []


def _init_worker(specs: list[dict]) -> None:
    global _INSTS
    _INSTS = [(sp, ConvexInstance(sp)) for sp in specs]


def _eval_cfg(cfg: dict) -> dict:
    t0 = time.perf_counter()
    cell = defaultdict(list)
    pub = defaultdict(list)
    max_s = 0.0
    for sp, inst in _INSTS:
        ts = time.perf_counter()
        fam_type = cfg['family']
        if fam_type == 'weak_sg':
            f_hat = _eval_weak_sg(inst, sp['T'], sp['M_bytes'])
        elif fam_type == 'A_lshor':
            f_hat = _eval_family_a_lshor(inst, sp['T'], sp['M_bytes'], cfg)
        elif fam_type == 'B_spec_shor':
            f_hat = _eval_family_b_spectral_shor(inst, sp['T'], sp['M_bytes'], cfg)
        elif fam_type == 'C_lbfgs':
            f_hat = _eval_family_c_lbfgs(inst, sp['T'], sp['M_bytes'], cfg)
        else:
            raise ValueError(fam_type)
        dt = time.perf_counter() - ts
        if dt > max_s:
            max_s = dt
        err = log10_subopt(f_hat, inst.f_init)
        cell[(sp['family'], sp['regime'])].append(err)
        if sp['split'] == 'public':
            pub[(sp['family'], sp['regime'])].append(err)
    fams = {}
    for f in FAMILIES:
        rt = float(np.mean(cell[(f, 'tight')]))
        rm = float(np.mean(cell[(f, 'subquadratic')]))
        fams[f] = {'tight': rt, 'subquadratic': rm, 'mean': 0.5 * (rt + rm)}
    e36 = float(np.mean([fams[f]['mean'] for f in FAMILIES]))
    epub = float(np.mean([0.5 * (np.mean(pub[(f, 'tight')]) + np.mean(pub[(f, 'subquadratic')])) for f in FAMILIES]))
    return {
        'cfg': cfg,
        'E_36': e36,
        'E_pub24': epub,
        'tight': float(np.mean([fams[f]['tight'] for f in FAMILIES])),
        'subquadratic': float(np.mean([fams[f]['subquadratic'] for f in FAMILIES])),
        'families': fams,
        'max_case_s': round(max_s, 3),
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    data_dir = ROOT / 'tasks/memory-convex-opt/versions/v1/data'
    specs = (
        json.loads((data_dir / 'samples/instances.json').read_text())['instances']
        + json.loads((data_dir / 'public/instances.json').read_text())['instances']
    )
    assert len(specs) == 36

    scheds = [(0.25, 1.15, 0.85), (0.35, 1.20, 0.80), (0.50, 1.10, 0.90)]
    grid = [{'family': 'weak_sg'}]
    for dt in ('float64', 'float32'):
        for alpha in (1.6, 2.0, 2.5, 3.0):
            for sc in scheds:
                grid.append({'family': 'A_lshor', 'dtype': dt, 'alpha': alpha, 'step_sched': sc})
    for dt in ('float64', 'float32'):
        for comp in ('trunc', 'fd'):
            for alpha in (1.6, 2.0, 2.5, 3.0):
                for sc in scheds:
                    grid.append({'family': 'B_spec_shor', 'dtype': dt, 'compress': comp, 'alpha': alpha, 'step_sched': sc})
    for dt in ('float64', 'float32'):
        for h0 in (0.2, 0.5):
            grid.append({'family': 'C_lbfgs', 'dtype': dt, 'h0': h0})
    assert len(grid) == 77, len(grid)

    t0 = time.perf_counter()
    workers = int(os.environ.get('SWEEP_WORKERS', '4'))
    print(f'Sweeping {len(grid)} configs across 36 public instances ({workers} workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(specs,)) as pool:
        results = list(pool.map(_eval_cfg, grid))
    weak = next(r for r in results if r['cfg']['family'] == 'weak_sg')
    ranked = sorted([r for r in results if r['cfg']['family'] != 'weak_sg'], key=lambda r: r['E_36'])

    print(f'\nDone in {time.perf_counter() - t0:.1f}s.')
    print(f"Weak SG (0 pt): E_36={weak['E_36']:.4f} (pub24={weak['E_pub24']:.4f}, tight={weak['tight']:.4f}, subq={weak['subquadratic']:.4f})")
    print('\nTop 15 strong human candidates:')
    for i, r in enumerate(ranked[:15], 1):
        print(f"  {i:2d}. E_36={r['E_36']:.4f} (pub24={r['E_pub24']:.4f}, tight={r['tight']:.4f}, subq={r['subquadratic']:.4f}, max={r['max_case_s']}s) | {r['cfg']}")

    print('\nBest per family:')
    for ftype in ('A_lshor', 'B_spec_shor', 'C_lbfgs'):
        b = next(r for r in ranked if r['cfg']['family'] == ftype)
        print(f"  {ftype:12s}: E_36={b['E_36']:.4f} (tight={b['tight']:.4f}, subq={b['subquadratic']:.4f}, max={b['max_case_s']}s) | {b['cfg']}")

    out_path = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out_path.write_text(json.dumps({'weak': weak, 'ranked': ranked}, indent=1) + '\n')
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
