"""Family 3: Dimension-adaptive and spatially adaptive sparse grids.

Literature:
- Smolyak (1963), Dokl. Akad. Nauk SSSR 4, 240-243
- Gerstner & Griebel (2003), Computing 71, 65-87 (dimension-adaptive tensor-product quadrature)
- Bungartz & Griebel (2004), Acta Numerica 13, 147-269 (sparse grids)
- Klimke & Wohlmuth (2005), ACM TOMS 31(4), 561-579 (hierarchical surplus indicator)
- Narayan & Jakeman (2014), Math. Comp. 83; Chkifa, Cohen & Schwab (2013) (symmetric R-Leja rules)
- Pfluger (2010), Spatially Adaptive Sparse Grids for High-Dimensional Problems (modified linear basis)
"""
import heapq
import itertools
from functools import lru_cache

import numpy as np

from adaptive import clenshaw_curtis_1d, gauss_patterson_1d


@lru_cache(maxsize=None)
def rleja_1d(max_level: int = 24) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Symmetric Chebyshev-Leja (R-Leja) nested rules on [0, 1] with 1, 3, 5, ..., 2*max_level+1 nodes."""
    grid = np.cos(np.pi * np.arange(4097) / 4096.0)
    pos_grid = grid[(grid > 0.0) & (grid <= 1.0)]
    nodes = [0.0]
    out = [(np.array([0.5]), np.array([1.0]))]
    for _ in range(1, max_level + 1):
        log_p = np.zeros_like(pos_grid)
        for z in nodes:
            log_p += np.log(np.maximum(np.abs(pos_grid - z) * np.abs(-pos_grid - z), 1e-300))
        t = float(pos_grid[int(np.argmax(log_p))])
        nodes.extend([-t, t])
        arr = np.sort(np.array(nodes, dtype=float))
        n = len(arr)
        V = np.zeros((n, n))
        V[0] = 1.0
        V[1] = arr
        for k in range(2, n):
            V[k] = ((2 * k - 1) * arr * V[k - 1] - (k - 1) * V[k - 2]) / k
        rhs = np.zeros(n)
        rhs[0] = 2.0
        w = np.linalg.solve(V, rhs)
        out.append(((arr + 1.0) / 2.0, w / 2.0))
    return tuple(out)


@lru_cache(maxsize=None)
def trap_nested_1d(max_level: int = 6) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Nested composite midpoint/trapezoidal rules on [0, 1]: 1, 3, 5, 9, 17, 33, 65 nodes."""
    out = [(np.array([0.5]), np.array([1.0]))]
    for lv in range(1, max_level + 1):
        n = (1 << lv) + 1
        x = np.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        w = np.full(n, h, dtype=float)
        w[0] = 0.5 * h
        w[-1] = 0.5 * h
        out.append((x, w))
    return tuple(out)


def _lagrange_interp_matrix(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Exact 1D polynomial interpolation matrix from x_src to x_dst via barycentric formula."""
    n = len(x_src)
    if n == 1:
        return np.ones((len(x_dst), 1), dtype=float)
    # Barycentric weights
    bw = np.ones(n, dtype=float)
    for j in range(n):
        diff = x_src[j] - x_src
        diff[j] = 1.0
        bw[j] = 1.0 / float(np.prod(diff))
    M = np.zeros((len(x_dst), n), dtype=float)
    for i, x0 in enumerate(x_dst):
        diff = x0 - x_src
        idx_zero = np.where(np.abs(diff) < 1e-14)[0]
        if len(idx_zero) > 0:
            M[i, idx_zero[0]] = 1.0
        else:
            terms = bw / diff
            M[i] = terms / np.sum(terms)
    return M


def _piecewise_lin_interp_matrix(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    n = len(x_src)
    M = np.zeros((len(x_dst), n), dtype=float)
    if n == 1:
        M[:, 0] = 1.0
        return M
    for i, x0 in enumerate(x_dst):
        pos = int(np.searchsorted(x_src, x0))
        if pos == 0:
            M[i, 0] = 1.0
        elif pos >= n:
            M[i, n - 1] = 1.0
        else:
            xL, xR = x_src[pos - 1], x_src[pos]
            t = (x0 - xL) / (xR - xL)
            M[i, pos - 1] = 1.0 - t
            M[i, pos] = t
    return M


@lru_cache(maxsize=None)
def _sg_rule_data(rule: str):
    """Precompute nested levels, integer node IDs, difference weights, and hierarchical surplus operators."""
    if rule == 'gp':
        raw = gauss_patterson_1d()
    elif rule == 'cc':
        raw = clenshaw_curtis_1d()
    elif rule == 'leja':
        raw = rleja_1d(24)
    elif rule == 'trap':
        raw = trap_nested_1d(6)
    else:
        raise ValueError(rule)

    finest_x = raw[-1][0]
    levels = []
    for lv, (x, w) in enumerate(raw):
        ids = np.array([int(np.argmin(np.abs(finest_x - xi))) for xi in x], dtype=int)
        if lv == 0:
            dw = w.copy()
            new_mask = np.ones(len(x), dtype=bool)
            E = np.ones((1, 1), dtype=float)
            b_int = np.abs(w.copy())
        else:
            xp, wp = raw[lv - 1]
            old_ids = set(int(np.argmin(np.abs(finest_x - xi))) for xi in xp)
            new_mask = np.array([gid not in old_ids for gid in ids], dtype=bool)
            old_mask = ~new_mask
            w_prev_emb = np.zeros_like(w)
            for x0, w0 in zip(xp, wp):
                w_prev_emb[int(np.argmin(np.abs(x - x0)))] = w0
            dw = w - w_prev_emb
            x_old = x[old_mask]
            x_new = x[new_mask]
            interp = _piecewise_lin_interp_matrix(x_old, x_new) if rule == 'trap' else _lagrange_interp_matrix(x_old, x_new)
            E = np.zeros((int(np.sum(new_mask)), len(x)), dtype=float)
            E[:, new_mask] = np.eye(int(np.sum(new_mask)))
            E[:, old_mask] = -interp
            b_int = np.abs(w[new_mask])
        levels.append({
            'x': x, 'w': w, 'dw': dw, 'ids': ids,
            'new_mask': new_mask, 'new_ids': ids[new_mask], 'new_x': x[new_mask],
            'n_new': int(np.sum(new_mask)), 'E': E, 'b_int': b_int,
        })
    return tuple(levels)


def dim_adaptive_sg(f, d: int, budget: int, rule: str = 'gp',
                    indicator: str = 'surp', w_err: float = 1.0) -> float:
    """Gerstner & Griebel (2003) dimension-adaptive generalized sparse grid."""
    levels = _sg_rule_data(rule)
    max_lv = len(levels) - 1
    cache = {}
    used = [0]

    def eval_index(k: tuple[int, ...]) -> tuple[float, float, int]:
        # Evaluate only the strictly new Cartesian points for multi-index k
        new_id_lists = [levels[kj]['new_ids'] for kj in k]
        new_x_lists = [levels[kj]['new_x'] for kj in k]
        pts = []
        keys = []
        for pos in itertools.product(*(range(len(il)) for il in new_id_lists)):
            key = tuple(int(new_id_lists[j][pos[j]]) for j in range(d))
            if key not in cache:
                keys.append(key)
                pts.append([float(new_x_lists[j][pos[j]]) for j in range(d)])
        if pts:
            vals = np.asarray(f(np.array(pts, dtype=float)), dtype=float)
            used[0] += len(vals)
            for key, val in zip(keys, vals):
                cache[key] = float(val)
        cost = len(pts)

        # Assemble tensor over full level-k grid (from cache)
        id_lists = [levels[kj]['ids'] for kj in k]
        shape = tuple(len(il) for il in id_lists)
        arr = np.empty(shape, dtype=float)
        for pos in itertools.product(*(range(s) for s in shape)):
            key = tuple(int(id_lists[j][pos[j]]) for j in range(d))
            arr[pos] = cache[key]

        # Integral surplus Delta_k I = (dw_{k_0} x ... x dw_{k_{d-1}}) arr
        cur = arr
        for j in range(d):
            cur = np.tensordot(cur, levels[k[j]]['dw'], axes=([0], [0]))
        delta_I = float(cur)

        if indicator == 'int':
            err = abs(delta_I)
        else:
            # L1 hierarchical surplus indicator (Klimke & Wohlmuth 2005)
            surp = arr
            for j in range(d):
                surp = np.tensordot(surp, levels[k[j]]['E'], axes=([0], [1]))
            surp = np.abs(surp)
            for j in range(d):
                surp = np.tensordot(surp, levels[k[j]]['b_int'], axes=([0], [0]))
            err = max(abs(delta_I), float(surp))
        return delta_I, err, max(cost, 1)

    root = (0,) * d
    dI0, err0, cost0 = eval_index(root)
    err_scale = max(err0, 1e-12)
    total_I = dI0

    def priority(err: float, cost: int) -> float:
        if w_err >= 1.0 - 1e-12:
            return err / float(cost)
        return w_err * (err / err_scale) + (1.0 - w_err) * (1.0 / float(cost))

    old = set()
    active = {root}
    heap = [(-priority(err0, cost0), 0, root)]
    tick = 1

    while heap:
        _, _, k = heapq.heappop(heap)
        if k not in active:
            continue
        active.remove(k)
        old.add(k)
        for j in range(d):
            if k[j] + 1 > max_lv:
                continue
            nb = list(k)
            nb[j] += 1
            nb_t = tuple(nb)
            if nb_t in old or nb_t in active:
                continue
            # Check admissibility: all backward neighbors must be in old
            admissible = True
            for i in range(d):
                if nb_t[i] > 0:
                    prev = list(nb_t)
                    prev[i] -= 1
                    if tuple(prev) not in old:
                        admissible = False
                        break
            if not admissible:
                continue
            # Compute exact cost of evaluating nb_t
            nb_cost = 1
            for i in range(d):
                nb_cost *= levels[nb_t[i]]['n_new']
            if used[0] + nb_cost > budget:
                continue
            dI, err, cost = eval_index(nb_t)
            total_I += dI
            active.add(nb_t)
            heapq.heappush(heap, (-priority(err, cost), tick, nb_t))
            tick += 1
    return float(total_I)


def _eval_modlin_1d(lv: int, idx: int, x: np.ndarray) -> np.ndarray:
    """Pfluger (2010) 1D boundary-modified linear hierarchical hat basis function."""
    if lv == 1:
        return np.ones_like(x)
    h_inv = float(1 << lv)
    if idx == 1:
        return np.maximum(0.0, 2.0 - h_inv * x)
    if idx == (1 << lv) - 1:
        return np.maximum(0.0, 2.0 - h_inv * (1.0 - x))
    return np.maximum(0.0, 1.0 - np.abs(h_inv * x - float(idx)))


def _vol_modlin_1d(lv: int, idx: int) -> float:
    if lv == 1:
        return 1.0
    if idx == 1 or idx == (1 << lv) - 1:
        return 2.0 / float(1 << lv)
    return 1.0 / float(1 << lv)


def _eval_stdlin_1d(lv: int, idx: int, x: np.ndarray) -> np.ndarray:
    """Standard 1D hierarchical hat basis with level-0 boundary nodes (0 and 1)."""
    if lv == 0:
        return (1.0 - x) if idx == 0 else x
    h_inv = float(1 << lv)
    return np.maximum(0.0, 1.0 - np.abs(h_inv * x - float(idx)))


def _vol_stdlin_1d(lv: int, idx: int) -> float:
    if lv == 0:
        return 0.5
    return 1.0 / float(1 << lv)


def spatially_adaptive_sg(f, d: int, budget: int, modified: bool = True) -> float:
    """Spatially adaptive hierarchical piecewise-linear sparse grid (Bungartz & Griebel 2004; Pfluger 2010)."""
    vol_1d = _vol_modlin_1d if modified else _vol_stdlin_1d

    def point_coord(key):
        lv, idx = key
        return np.array([float(idx[j]) / float(1 << lv[j]) if lv[j] > 0 else float(idx[j]) for j in range(d)])

    def point_vol(key):
        lv, idx = key
        v = 1.0
        for j in range(d):
            v *= vol_1d(lv[j], idx[j])
        return v

    def parents_of(key):
        lv, idx = key
        pars = []
        min_lv = 1 if modified else 0
        for j in range(d):
            if lv[j] > min_lv:
                if lv[j] == 1 and not modified:
                    for b in (0, 1):
                        plv2, pidx2 = list(lv), list(idx)
                        plv2[j], pidx2[j] = 0, b
                        pars.append((tuple(plv2), tuple(pidx2)))
                else:
                    plv, pidx = list(lv), list(idx)
                    plv[j] -= 1
                    p_i = idx[j] // 2
                    if p_i % 2 == 0:
                        p_i += 1
                    pidx[j] = p_i
                    pars.append((tuple(plv), tuple(pidx)))
        return pars

    def children_of(key):
        lv, idx = key
        ch = []
        for j in range(d):
            if lv[j] == 0:
                nlv, nidx = list(lv), list(idx)
                nlv[j], nidx[j] = 1, 1
                ch.append((tuple(nlv), tuple(nidx)))
            else:
                for delta in (-1, 1):
                    nlv, nidx = list(lv), list(idx)
                    nlv[j] += 1
                    nidx[j] = 2 * idx[j] + delta
                    ch.append((tuple(nlv), tuple(nidx)))
        return ch

    # Pre-allocated vectorized arrays for fast C-speed basis evaluation (up to budget points)
    arr_lv = np.empty((budget, d), dtype=np.int32)
    arr_idx = np.empty((budget, d), dtype=np.int32)
    arr_hinv = np.empty((budget, d), dtype=np.float64)
    arr_kind = np.empty((budget, d), dtype=np.int8)  # 0:const(1), 1:mod_left, 2:mod_right, 3:hat, 4:std_0, 5:std_1
    arr_surp = np.empty(budget, dtype=np.float64)
    m_cur = [0]
    grid_set = set()
    used = [0]
    total_I = [0.0]
    heap = []
    tick = [0]

    def eval_interpolant(X: np.ndarray) -> np.ndarray:
        m = m_cur[0]
        if m == 0:
            return np.zeros(len(X), dtype=float)
        # X: (B, d) -> evaluate (m, B) product across axes
        B = len(X)
        prod = np.ones((m, B), dtype=np.float64)
        for j in range(d):
            xj = X[None, :, j]  # (1, B)
            kj = arr_kind[:m, j]
            hj = arr_hinv[:m, j:j + 1]
            ij = arr_idx[:m, j:j + 1].astype(np.float64)
            val = np.maximum(0.0, 1.0 - np.abs(hj * xj - ij))
            if modified:
                m0 = kj == 0
                if np.any(m0):
                    val[m0] = 1.0
                m1 = kj == 1
                if np.any(m1):
                    val[m1] = np.maximum(0.0, 2.0 - hj[m1] * xj)
                m2 = kj == 2
                if np.any(m2):
                    val[m2] = np.maximum(0.0, 2.0 - hj[m2] * (1.0 - xj))
            else:
                m4 = kj == 4
                if np.any(m4):
                    val[m4] = 1.0 - xj
                m5 = kj == 5
                if np.any(m5):
                    val[m5] = xj
            prod *= val
        return arr_surp[:m] @ prod

    def append_node(k, v: float):
        pos = m_cur[0]
        lv, idx = k
        for j in range(d):
            arr_lv[pos, j] = lv[j]
            arr_idx[pos, j] = idx[j]
            arr_hinv[pos, j] = float(1 << lv[j])
            if modified:
                if lv[j] == 1:
                    arr_kind[pos, j] = 0
                elif idx[j] == 1:
                    arr_kind[pos, j] = 1
                elif idx[j] == (1 << lv[j]) - 1:
                    arr_kind[pos, j] = 2
                else:
                    arr_kind[pos, j] = 3
            else:
                if lv[j] == 0:
                    arr_kind[pos, j] = 4 if idx[j] == 0 else 5
                else:
                    arr_kind[pos, j] = 3
        arr_surp[pos] = v
        m_cur[0] += 1
        grid_set.add(k)

    def add_batch_by_level(keys_to_add: list):
        missing = {}
        stack = [k for k in keys_to_add if k not in grid_set]
        while stack:
            k = stack.pop()
            if k in grid_set or k in missing:
                continue
            missing[k] = sum(k[0])
            for p in parents_of(k):
                if p not in grid_set and p not in missing:
                    stack.append(p)
        if not missing or used[0] + len(missing) > budget:
            return
        ordered = sorted(missing.keys(), key=lambda k: (sum(k[0]), k))
        X = np.array([point_coord(k) for k in ordered], dtype=float)
        Y = np.asarray(f(X), dtype=float)
        used[0] += len(Y)
        start = 0
        while start < len(ordered):
            cur_sum = sum(ordered[start][0])
            end = start + 1
            while end < len(ordered) and sum(ordered[end][0]) == cur_sum:
                end += 1
            pred = eval_interpolant(X[start:end])
            for idx_loc in range(start, end):
                k = ordered[idx_loc]
                v = float(Y[idx_loc] - pred[idx_loc - start])
                vol = point_vol(k)
                append_node(k, v)
                total_I[0] += v * vol
                heapq.heappush(heap, (-abs(v) * vol, tick[0], k))
                tick[0] += 1
            start = end

    if modified:
        init_keys = [((1,) * d, (1,) * d)]
        add_batch_by_level(init_keys)
        if used[0] + 2 * d <= budget:
            add_batch_by_level(children_of(((1,) * d, (1,) * d)))
    else:
        init_keys = [((0,) * d, corner) for corner in itertools.product((0, 1), repeat=d)]
        add_batch_by_level(init_keys)

    while heap and used[0] < budget:
        _, _, k = heapq.heappop(heap)
        ch = [c for c in children_of(k) if c not in grid_set]
        if not ch:
            continue
        needed = set()
        stack = list(ch)
        while stack:
            node = stack.pop()
            if node in grid_set or node in needed:
                continue
            needed.add(node)
            for p in parents_of(node):
                if p not in grid_set and p not in needed:
                    stack.append(p)
        if used[0] + len(needed) <= budget:
            add_batch_by_level(ch)
        else:
            for c in ch:
                if used[0] >= budget:
                    break
                add_batch_by_level([c])
    return float(total_I[0])
