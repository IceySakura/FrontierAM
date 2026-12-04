"""Family 2: h-adaptive and hp-adaptive cubature methods.

Literature:
- Kronrod (1965); Laurie (1997), Math. Comp. 66(219), 1133-1145 (Gauss-Kronrod quadrature)
- Shampine (2008), J. Comput. Appl. Math. 211(2), 131-140 (adaptive tensor Gauss-Kronrod)
- Berntsen, Espelid & Genz (1991), ACM TOMS 17(4), 437-451 (DCUHRE error safeguards & null rules)
- Stroud (1971), Approximate Calculation of Multiple Integrals (C_n: 5-2 degree-5 rule, 2d^2 + 1 pts)
- Patterson (1968), Math. Comp. 22, 847-856 (nested Gauss-Patterson rules)
- Gui & Babuska (1986); Gonnet (2010), ACM TOMS 37(3) (hp-adaptive nested quadrature)
"""
import heapq
import itertools
import math
from functools import lru_cache

import numpy as np

from baselines import genz_malik_points, qmc_mean


@lru_cache(maxsize=None)
def gauss_kronrod_1d(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1D Gauss-Kronrod (G_k, K_{2k+1}) nodes and weights on [0, 1]."""
    gn, gw = np.polynomial.legendre.leggauss(k)
    m = k + 1
    gx, gxw = np.polynomial.legendre.leggauss(2 * k + 2)
    P = np.zeros((m + 1, len(gx)))
    P[0] = 1.0
    if m >= 1:
        P[1] = gx
    for j in range(2, m + 1):
        P[j] = ((2 * j - 1) * gx * P[j - 1] - (j - 1) * P[j - 2]) / j
    e_idx = list(range(m % 2, m, 2))
    q_idx = list(range(1, k + 1, 2))
    if e_idx:
        w_pk = gxw * P[k]
        M = (P[q_idx] * w_pk[None, :]) @ P[e_idx].T
        rhs = -((P[q_idx] * w_pk[None, :]) @ P[m])
        c = np.linalg.solve(M, rhs)
    else:
        c = np.array([])
    leg_coef = np.zeros(m + 1)
    leg_coef[m] = 1.0
    for idx, val in zip(e_idx, c):
        leg_coef[idx] = val
    st_nodes = np.sort(np.real(np.polynomial.legendre.legroots(leg_coef)))
    st_nodes = 0.5 * (st_nodes - st_nodes[::-1])
    nodes = np.sort(np.concatenate([gn, st_nodes]))
    n_tot = len(nodes)
    V = np.zeros((n_tot, n_tot))
    V[0] = 1.0
    if n_tot > 1:
        V[1] = nodes
    for j in range(2, n_tot):
        V[j] = ((2 * j - 1) * nodes * V[j - 1] - (j - 1) * V[j - 2]) / j
    rhs_w = np.zeros(n_tot)
    rhs_w[0] = 2.0
    weights = np.linalg.solve(V, rhs_w)
    gw_emb = np.zeros(n_tot)
    for x0, w0 in zip(gn, gw):
        gw_emb[int(np.argmin(np.abs(nodes - x0)))] = w0
    return (nodes + 1.0) / 2.0, weights / 2.0, gw_emb / 2.0


@lru_cache(maxsize=None)
def gauss_patterson_1d() -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Nested Gauss-Patterson rules on [0, 1] for levels 0..5 (1, 3, 7, 15, 31, 63 nodes)."""
    nodes_list = [np.array([0.0])]
    weights_list = [np.array([2.0])]
    for _ in range(5):
        prev = nodes_list[-1]
        p = len(prev)
        m = p + 1
        gx, gw = np.polynomial.legendre.leggauss(2 * p + 2)
        omega = np.ones_like(gx)
        for xi in prev:
            omega *= 2.0 * (gx - xi)
        k_eq = m // 2
        P = np.zeros((m + 1, len(gx)))
        P[0] = 1.0
        P[1] = gx
        for j in range(2, m + 1):
            P[j] = ((2 * j - 1) * gx * P[j - 1] - (j - 1) * P[j - 2]) / j
        even_idx = [2 * j for j in range(k_eq)]
        odd_idx = [2 * i + 1 for i in range(k_eq)]
        w_om = gw * omega
        M = (P[odd_idx] * w_om[None, :]) @ P[even_idx].T
        rhs = -((P[odd_idx] * w_om[None, :]) @ P[m])
        c_even = np.linalg.solve(M, rhs)
        leg_coef = np.zeros(m + 1)
        leg_coef[m] = 1.0
        for j, idx in enumerate(even_idx):
            leg_coef[idx] = c_even[j]
        new_nodes = np.sort(np.real(np.polynomial.legendre.legroots(leg_coef)))
        new_nodes = 0.5 * (new_nodes - new_nodes[::-1])
        all_nodes = np.sort(np.concatenate([prev, new_nodes]))
        n_tot = len(all_nodes)
        V = np.zeros((n_tot, n_tot))
        V[0] = 1.0
        V[1] = all_nodes
        for j in range(2, n_tot):
            V[j] = ((2 * j - 1) * all_nodes * V[j - 1] - (j - 1) * V[j - 2]) / j
        rhs_w = np.zeros(n_tot)
        rhs_w[0] = 2.0
        w_all = np.linalg.solve(V, rhs_w)
        nodes_list.append(all_nodes)
        weights_list.append(w_all)
    return tuple(((x + 1.0) / 2.0, w / 2.0) for x, w in zip(nodes_list, weights_list))


@lru_cache(maxsize=None)
def clenshaw_curtis_1d() -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Nested Clenshaw-Curtis rules on [0, 1] for levels 0..6 (1, 3, 5, 9, 17, 33, 65 nodes)."""
    out = [(np.array([0.5]), np.array([1.0]))]
    for lv in range(1, 7):
        n = (1 << lv) + 1
        j = np.arange(n)
        x = 0.5 * (1.0 - np.cos(np.pi * j / (n - 1)))
        # Waldvogel (2006) exact DCT weights on [-1, 1], scaled by 1/2
        N = n - 1
        c = np.zeros(n)
        c[0::2] = 2.0 / (1.0 - np.arange(0, n, 2) ** 2)
        v = np.concatenate([c, c[-2:0:-1]])
        w = np.real(np.fft.ifft(v))[:n]
        w[0] *= 0.5
        w[-1] *= 0.5
        # Normalize exact sum to 1 (handles endpoint doubling cleanly)
        w = w / np.sum(w)
        out.append((x, w))
    return tuple(out)


def _tensor_contract(arr: np.ndarray, weights_per_axis: list[np.ndarray]) -> float:
    cur = arr
    for w in weights_per_axis:
        cur = np.tensordot(cur, w, axes=([0], [0]))
    return float(cur)


def _eval_gk_box(y_flat: np.ndarray, d: int, m: int, vol: float,
                 wk: np.ndarray, wg: np.ndarray, split_mode: str) -> tuple[float, float, int]:
    arr = y_flat.reshape((m,) * d)
    rk = vol * _tensor_contract(arr, [wk] * d)
    rg = vol * _tensor_contract(arr, [wg] * d)
    dw = wk - wg
    dir_errs = []
    for j in range(d):
        if split_mode == 'dir':
            wts = [dw if i == j else wk for i in range(d)]
            ej = abs(vol * _tensor_contract(arr, wts))
        else:
            # Contract axis j with dw, then weighted L1 average over remaining axes
            sub = np.tensordot(arr, dw, axes=([j], [0]))
            sub = np.abs(sub)
            for _ in range(d - 1):
                sub = np.tensordot(sub, wk, axes=([0], [0]))
            ej = float(vol * sub)
        dir_errs.append(ej)
    err = max(abs(rk - rg), sum(dir_errs))
    axis = int(np.argmax(dir_errs))
    return rk, err, axis


def gk_adaptive(f, d: int, budget: int, seed: int, m_req: int, split_mode: str = 'dir') -> float:
    """h-adaptive tensor-product Gauss-Kronrod cubature (Laurie 1997; Shampine 2008)."""
    allowed = [15, 11, 9, 7, 5, 3]
    valid = [m for m in allowed if m <= m_req and (m ** d) <= budget]
    if not valid:
        return qmc_mean(f, d, budget, seed, 'dnb2')
    m = valid[0]
    k = (m - 1) // 2
    nodes, wk, wg = gauss_kronrod_1d(k)
    n_box = m ** d
    unit_grid = np.array(list(itertools.product(nodes, repeat=d)), dtype=float)

    lo0, hi0 = np.zeros(d), np.ones(d)
    y0 = np.asarray(f(lo0 + unit_grid * (hi0 - lo0)), dtype=float)
    r0, e0, a0 = _eval_gk_box(y0, d, m, 1.0, wk, wg, split_mode)
    heap = [(-e0, 0, lo0, hi0, r0, a0)]
    total, used, tick = r0, n_box, 1

    while heap and used + 2 * n_box <= budget:
        neg_e, _, lo, hi, r_par, axis = heapq.heappop(heap)
        total -= r_par
        mid = 0.5 * (lo[axis] + hi[axis])
        lo1, hi1 = lo.copy(), hi.copy()
        hi1[axis] = mid
        lo2, hi2 = lo.copy(), hi.copy()
        lo2[axis] = mid
        pts = np.vstack([lo1 + unit_grid * (hi1 - lo1), lo2 + unit_grid * (hi2 - lo2)])
        y_both = np.asarray(f(pts), dtype=float)
        vol = float(np.prod(hi1 - lo1))
        r1, e1, a1 = _eval_gk_box(y_both[:n_box], d, m, vol, wk, wg, split_mode)
        r2, e2, a2 = _eval_gk_box(y_both[n_box:], d, m, vol, wk, wg, split_mode)
        # Berntsen-Espelid-Genz (1991) parent-child discrepancy safeguard
        disc = abs((r1 + r2) - r_par)
        if e1 + e2 < disc:
            scale = disc / max(e1 + e2, 1e-30)
            if e1 + e2 > 1e-30:
                e1 *= scale
                e2 *= scale
            else:
                e1 = e2 = 0.5 * disc
        total += r1 + r2
        heapq.heappush(heap, (-e1, tick, lo1, hi1, r1, a1))
        tick += 1
        heapq.heappush(heap, (-e2, tick, lo2, hi2, r2, a2))
        tick += 1
        used += 2 * n_box
    return float(total)


def dcuhre_gm7(f, d: int, budget: int) -> float:
    """Enhanced Genz-Malik (1980) degree-7/5 h-adaptive cubature with DCUHRE (1991) error safeguards."""
    offsets, (g1, g2, g3, g4, g5) = genz_malik_points(d)
    n = len(offsets)
    w7 = [(12824 - 9120 * d + 400 * d * d) / 19683, 980 / 6561, (1820 - 400 * d) / 19683,
          200 / 19683, 6859 / 19683 / (2 ** d)]
    w5 = [(729 - 950 * d + 50 * d * d) / 729, 245 / 486, (265 - 100 * d) / 1458, 25 / 729]
    # Embedded degree-3 rule using center + g2 (l2 = sqrt(9/70))
    l2_sq = 9.0 / 70.0
    w3_g2 = 1.0 / (6.0 * l2_sq)
    w3_g1 = 1.0 - 2.0 * d * w3_g2

    def eval_box(y, half):
        s = [y[g1].sum(), y[g2].sum(), y[g3].sum(), y[g4].sum(), y[g5].sum()]
        vol = float(np.prod(2.0 * half))
        r7 = vol * sum(wi * si for wi, si in zip(w7, s))
        r5 = vol * sum(wi * si for wi, si in zip(w5, s[:4]))
        r3 = vol * (w3_g1 * s[0] + w3_g2 * s[1])
        e75 = abs(r7 - r5)
        e53 = abs(r5 - r3)
        # DCUHRE (1991) ratio safeguard against accidental cancellation
        err = max(e75, 0.1 * e53) if e53 > 0 else e75
        c = y[0]
        diff = [abs(y[1 + 2 * i] + y[2 + 2 * i] - 2 * c
                    - (y[1 + 2 * d + 2 * i] + y[2 + 2 * d + 2 * i] - 2 * c) / 7.0)
                for i in range(d)]
        return r7, err, int(np.argmax(diff))

    center, half = np.full(d, 0.5), np.full(d, 0.5)
    y0 = np.asarray(f(center + offsets * half), dtype=float)
    r0, e0, a0 = eval_box(y0, half)
    heap, used, total, tick = [(-e0, 0, center, half, r0, a0)], n, r0, 1
    while heap and used + 2 * n <= budget:
        _, _, c, h, r_par, axis = heapq.heappop(heap)
        total -= r_par
        h2 = h.copy()
        h2[axis] *= 0.5
        c1, c2 = c.copy(), c.copy()
        c1[axis] -= h2[axis]
        c2[axis] += h2[axis]
        pts = np.vstack([c1 + offsets * h2, c2 + offsets * h2])
        yb = np.asarray(f(pts), dtype=float)
        r1, e1, a1 = eval_box(yb[:n], h2)
        r2, e2, a2 = eval_box(yb[n:], h2)
        disc = abs((r1 + r2) - r_par)
        if e1 + e2 < disc:
            scale = disc / max(e1 + e2, 1e-30)
            if e1 + e2 > 1e-30:
                e1 *= scale
                e2 *= scale
            else:
                e1 = e2 = 0.5 * disc
        total += r1 + r2
        heapq.heappush(heap, (-e1, tick, c1, h2, r1, a1))
        tick += 1
        heapq.heappush(heap, (-e2, tick, c2, h2, r2, a2))
        tick += 1
        used += 2 * n
    return float(total)


def stroud_h5(f, d: int, budget: int) -> float:
    """h-adaptive Stroud (1971) C_n: 5-2 degree-5/3 cubature (2d^2 + 1 points per box)."""
    r = math.sqrt(3.0 / 5.0)
    C = 25.0 / 324.0
    B = (70.0 - 25.0 * d) / 162.0
    A = (25.0 * d * d - 115.0 * d + 162.0) / 162.0
    B3 = 5.0 / 18.0
    A3 = 1.0 - 5.0 * d / 9.0

    rows = [np.zeros(d)]
    for i in range(d):
        for s in (-1.0, 1.0):
            e = np.zeros(d)
            e[i] = s * r
            rows.append(e)
    pair_start = 1 + 2 * d
    for i in range(d):
        for j in range(i + 1, d):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    e = np.zeros(d)
                    e[i], e[j] = si * r, sj * r
                    rows.append(e)
    offsets = np.array(rows, dtype=float)
    n = len(offsets)

    def eval_box(y, half):
        vol = float(np.prod(2.0 * half))
        s0 = y[0]
        s1 = float(np.sum(y[1:pair_start]))
        s2 = float(np.sum(y[pair_start:]))
        r5 = vol * (A * s0 + B * s1 + C * s2)
        r3 = vol * (A3 * s0 + B3 * s1)
        err = abs(r5 - r3)
        # Directional curvature proxy via axial 2nd differences
        diff = [abs(y[1 + 2 * i] + y[2 + 2 * i] - 2.0 * s0) for i in range(d)]
        return r5, err, int(np.argmax(diff))

    center, half = np.full(d, 0.5), np.full(d, 0.5)
    y0 = np.asarray(f(center + offsets * half), dtype=float)
    r0, e0, a0 = eval_box(y0, half)
    heap, used, total, tick = [(-e0, 0, center, half, r0, a0)], n, r0, 1
    while heap and used + 2 * n <= budget:
        _, _, c, h, r_par, axis = heapq.heappop(heap)
        total -= r_par
        h2 = h.copy()
        h2[axis] *= 0.5
        c1, c2 = c.copy(), c.copy()
        c1[axis] -= h2[axis]
        c2[axis] += h2[axis]
        pts = np.vstack([c1 + offsets * h2, c2 + offsets * h2])
        yb = np.asarray(f(pts), dtype=float)
        r1, e1, a1 = eval_box(yb[:n], h2)
        r2, e2, a2 = eval_box(yb[n:], h2)
        disc = abs((r1 + r2) - r_par)
        if e1 + e2 < disc:
            scale = disc / max(e1 + e2, 1e-30)
            if e1 + e2 > 1e-30:
                e1 *= scale
                e2 *= scale
            else:
                e1 = e2 = 0.5 * disc
        total += r1 + r2
        heapq.heappush(heap, (-e1, tick, c1, h2, r1, a1))
        tick += 1
        heapq.heappush(heap, (-e2, tick, c2, h2, r2, a2))
        tick += 1
        used += 2 * n
    return float(total)


@lru_cache(maxsize=None)
def _nested_rule_tables(rule: str):
    """Return per-level (nodes, weights, embed_weights_of_prev_level, index_map_to_finest)."""
    raw = gauss_patterson_1d() if rule == 'gp' else clenshaw_curtis_1d()
    finest_x = raw[-1][0]
    tables = []
    for lv, (x, w) in enumerate(raw):
        idx = np.array([int(np.argmin(np.abs(finest_x - xi))) for xi in x], dtype=int)
        if lv == 0:
            w_prev = np.zeros_like(w)
        else:
            xp, wp = raw[lv - 1]
            w_prev = np.zeros_like(w)
            for x0, w0 in zip(xp, wp):
                w_prev[int(np.argmin(np.abs(x - x0)))] = w0
        tables.append((x, w, w_prev, idx))
    return tuple(tables)


def hp_adaptive(f, d: int, budget: int, seed: int, rule: str = 'gp', tau: float = 0.25) -> float:
    """Anisotropic hp-adaptive nested Gauss-Patterson / Clenshaw-Curtis cubature (Gui & Babuska 1986; Gonnet 2010)."""
    tables = _nested_rule_tables(rule)
    max_lv = len(tables) - 1
    sizes = [len(t[0]) for t in tables]

    # Starting level per axis
    if (sizes[1] ** d) <= budget // 4:
        init_levels = (1,) * d
    elif (sizes[1] ** d) <= budget:
        init_levels = (1,) * d
    else:
        # d=8 where 3^8 > 2048: fall back cleanly to nested low-level h-adaptive or dnb2
        return qmc_mean(f, d, budget, seed, 'dnb2')

    used = [0]

    def build_box(lo: np.ndarray, hi: np.ndarray, levels: tuple[int, ...],
                  cache: dict, ratios: list[float]):
        # Gather missing points in this box
        idx_lists = [tables[lv][3] for lv in levels]
        x_lists = [lo[j] + (hi[j] - lo[j]) * tables[levels[j]][0] for j in range(d)]
        missing_keys = []
        missing_pts = []
        for combo_pos in itertools.product(*(range(len(il)) for il in idx_lists)):
            key = tuple(int(idx_lists[j][combo_pos[j]]) for j in range(d))
            if key not in cache:
                missing_keys.append(key)
                missing_pts.append([x_lists[j][combo_pos[j]] for j in range(d)])
        if missing_pts:
            vals = np.asarray(f(np.array(missing_pts, dtype=float)), dtype=float)
            used[0] += len(vals)
            for k_pt, v_pt in zip(missing_keys, vals):
                cache[k_pt] = float(v_pt)
        # Assemble value tensor
        shape = tuple(len(il) for il in idx_lists)
        arr = np.empty(shape, dtype=float)
        for combo_pos in itertools.product(*(range(s) for s in shape)):
            key = tuple(int(idx_lists[j][combo_pos[j]]) for j in range(d))
            arr[combo_pos] = cache[key]
        vol = float(np.prod(hi - lo))
        w_list = [tables[levels[j]][1] for j in range(d)]
        I_cur = vol * _tensor_contract(arr, w_list)
        dir_errs = []
        for j in range(d):
            dw = tables[levels[j]][1] - tables[levels[j]][2]
            sub = np.tensordot(arr, dw, axes=([j], [0]))
            sub = np.abs(sub)
            for i in range(d):
                if i != j:
                    sub = np.tensordot(sub, np.abs(w_list[i]), axes=([0], [0]))
            dir_errs.append(float(vol * sub))
        err = sum(dir_errs)
        axis = int(np.argmax(dir_errs))
        return {
            'lo': lo, 'hi': hi, 'levels': levels, 'cache': cache,
            'I': I_cur, 'err': err, 'axis': axis, 'dir_errs': dir_errs,
            'ratios': list(ratios),
        }

    root = build_box(np.zeros(d), np.ones(d), init_levels, {}, [0.0] * d)
    heap = [(-root['err'], 0, root)]
    total, tick = root['I'], 1
    deferred = []

    while heap:
        _, _, box = heapq.heappop(heap)
        rem = budget - used[0]
        if rem <= 0:
            break
        lv = box['levels']
        axis = box['axis']
        # Compute p-refinement cost along axis
        can_p = lv[axis] < max_lv
        if can_p:
            other_prod = 1
            for i in range(d):
                if i != axis:
                    other_prod *= sizes[lv[i]]
            cost_p = (sizes[lv[axis] + 1] - sizes[lv[axis]]) * other_prod
        else:
            cost_p = budget + 1

        # Compute h-refinement child levels along axis (drop axis level to base 1, keep others capped)
        h_lv = list(lv)
        h_lv[axis] = max(1, min(lv[axis] - 1, 2))
        while 2 * math.prod(sizes[x] for x in h_lv) > rem and any(x > 1 for x in h_lv):
            k_max = int(np.argmax(h_lv))
            h_lv[k_max] -= 1
        h_lv_t = tuple(h_lv)
        cost_h = 2 * math.prod(sizes[x] for x in h_lv_t)

        # Smoothness decision: p-refine when previous decay ratio < tau (or initial level 1)
        want_p = can_p and cost_p <= rem and (lv[axis] <= 1 or box['ratios'][axis] < tau)
        if want_p:
            total -= box['I']
            old_ej = box['dir_errs'][axis]
            new_lv = list(lv)
            new_lv[axis] += 1
            new_box = build_box(box['lo'], box['hi'], tuple(new_lv), box['cache'], box['ratios'])
            new_ej = new_box['dir_errs'][axis]
            new_box['ratios'][axis] = new_ej / max(old_ej, 1e-30) if old_ej > 1e-15 else 0.0
            total += new_box['I']
            heapq.heappush(heap, (-new_box['err'], tick, new_box))
            tick += 1
        elif cost_h <= rem:
            total -= box['I']
            lo, hi = box['lo'], box['hi']
            mid = 0.5 * (lo[axis] + hi[axis])
            lo1, hi1 = lo.copy(), hi.copy()
            hi1[axis] = mid
            lo2, hi2 = lo.copy(), hi.copy()
            lo2[axis] = mid
            # Batch evaluate both child boxes simultaneously
            x_lists1 = [lo1[j] + (hi1[j] - lo1[j]) * tables[h_lv_t[j]][0] for j in range(d)]
            x_lists2 = [lo2[j] + (hi2[j] - lo2[j]) * tables[h_lv_t[j]][0] for j in range(d)]
            idx_lists = [tables[h_lv_t[j]][3] for j in range(d)]
            combos = list(itertools.product(*(range(len(il)) for il in idx_lists)))
            pts1 = np.array([[x_lists1[j][c[j]] for j in range(d)] for c in combos], dtype=float)
            pts2 = np.array([[x_lists2[j][c[j]] for j in range(d)] for c in combos], dtype=float)
            yb = np.asarray(f(np.vstack([pts1, pts2])), dtype=float)
            used[0] += len(yb)
            n_c = len(combos)
            cache1 = {tuple(int(idx_lists[j][c[j]]) for j in range(d)): float(yb[idx_k])
                      for idx_k, c in enumerate(combos)}
            cache2 = {tuple(int(idx_lists[j][c[j]]) for j in range(d)): float(yb[n_c + idx_k])
                      for idx_k, c in enumerate(combos)}
            child_ratios = list(box['ratios'])
            child_ratios[axis] = 0.0
            b1 = build_box(lo1, hi1, h_lv_t, cache1, child_ratios)
            b2 = build_box(lo2, hi2, h_lv_t, cache2, child_ratios)
            disc = abs((b1['I'] + b2['I']) - box['I'])
            if b1['err'] + b2['err'] < disc:
                sc = disc / max(b1['err'] + b2['err'], 1e-30)
                if b1['err'] + b2['err'] > 1e-30:
                    b1['err'] *= sc
                    b2['err'] *= sc
                else:
                    b1['err'] = b2['err'] = 0.5 * disc
            total += b1['I'] + b2['I']
            heapq.heappush(heap, (-b1['err'], tick, b1))
            tick += 1
            heapq.heappush(heap, (-b2['err'], tick, b2))
            tick += 1
        elif can_p and cost_p <= rem:
            total -= box['I']
            old_ej = box['dir_errs'][axis]
            new_lv = list(lv)
            new_lv[axis] += 1
            new_box = build_box(box['lo'], box['hi'], tuple(new_lv), box['cache'], box['ratios'])
            new_ej = new_box['dir_errs'][axis]
            new_box['ratios'][axis] = new_ej / max(old_ej, 1e-30) if old_ej > 1e-15 else 0.0
            total += new_box['I']
            heapq.heappush(heap, (-new_box['err'], tick, new_box))
            tick += 1
        else:
            deferred.append(box)
    return float(total)
