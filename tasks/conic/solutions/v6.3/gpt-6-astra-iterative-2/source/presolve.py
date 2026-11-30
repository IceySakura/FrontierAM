"""Eliminate fixed variables and constant polyhedral rows, with dual recovery."""
import numpy as np
from scipy import sparse


def affine_equalities(p, csr, equality, polyhedral, widths):
    from native import library
    lib = library()
    roots = np.empty(p.n, dtype=np.int32)
    weights, offsets = np.empty(p.n), np.empty(p.n)
    used = np.zeros(p.m, dtype=np.uint8)
    eliminated = lib.affine_reduce(p.n, p.m, csr.indptr, csr.indices, csr.data, p.b,
                                  equality.astype(np.uint8), roots, weights, offsets, used)
    if eliminated <= 0 or not np.isfinite(weights).all() or not np.isfinite(offsets).all():
        return p, None
    if np.max(np.abs(weights), initial=0.) > 1e12:
        return p, None
    varying = roots != p.n
    free_roots, mapping = np.unique(roots[varying], return_inverse=True)
    nf = len(free_roots)
    mapped = np.full(p.n, -1, dtype=np.int32)
    mapped[varying] = mapping
    T = sparse.csc_matrix((weights[varying], (np.flatnonzero(varying), mapping)), shape=(p.n, nf))
    Afree = (p.A @ T).tocsc()
    Afree.eliminate_zeros()
    bb = p.b - p.A @ offsets
    keep = used == 0
    empty = (np.diff(Afree.tocsr().indptr) == 0) & polyhedral
    harmless = np.where(equality, np.abs(bb) <= 1e-13 * (1 + np.max(np.abs(p.b), initial=0.)), bb >= 0.)
    keep[empty & harmless] = False
    kept = np.flatnonzero(keep)
    cones, offset = [], 0
    for c, width in zip(p.cones, widths):
        count = np.count_nonzero(keep[offset:offset + width])
        if count:
            cones.append(dict(type=c["type"], dim=count if c["type"] in ("zero", "nonnegative") else c["dim"]))
        offset += width
    reduced = type(p)((T.T @ p.P @ T).tocsc(), np.asarray(T.T @ (p.q + p.P @ offsets)),
                      Afree[kept].tocsc(), bb[kept], cones)

    def recover(result):
        if result is None:
            return None
        status = result["status"]
        out = dict(status=status)
        if "x" in result:
            out["x"] = T @ result["x"]
            if status == "solved":
                out["x"] += offsets
        if "s" in result:
            s = bb.copy() if status == "solved" else np.zeros(p.m)
            s[equality] = 0.
            s[kept] = result["s"]
            out["s"] = s
        if "z" in result:
            z = np.zeros(p.m)
            z[kept] = result["z"]
            residual = p.at @ z
            if status == "solved":
                residual += p.P @ out["x"] + p.q
            gradient = np.r_[residual, 0.]
            status_code = lib.affine_recover(p.n, p.m, csr.indptr, csr.indices,
                                             csr.data, used, gradient, z)
            if status_code < 0:
                return None
            out["z"] = z
        return out

    return reduced, recover


def fixed_variables(p):
    equality = np.zeros(p.m, dtype=bool)
    polyhedral = np.zeros(p.m, dtype=bool)
    offset = 0
    widths = []
    for c in p.cones:
        kind, d = c["type"], c["dim"]
        width = d * (d + 1) // 2 if kind == "psd" else d
        if kind == "zero":
            equality[offset:offset + width] = True
        if kind in ("zero", "nonnegative"):
            polyhedral[offset:offset + width] = True
        widths.append(width)
        offset += width
    if not np.any(equality):
        return p, None
    csr = p.A_csr
    counts = np.diff(csr.indptr)
    if p.n > 30 and np.count_nonzero(equality & (counts == 2)) >= 10:
        reduced, recover = affine_equalities(p, csr, equality, polyhedral, widths)
        if recover is not None:
            return reduced, recover
    rows = np.flatnonzero(equality & (counts == 1))
    if not len(rows):
        return p, None
    col = csr.indices[csr.indptr[rows]]
    value = csr.data[csr.indptr[rows]]
    order = np.lexsort((-np.abs(value), col))
    _, first = np.unique(col[order], return_index=True)
    selected = order[first]
    rows, fixed, value = rows[selected], col[selected], value[selected]
    x0 = np.zeros(p.n)
    x0[fixed] = p.b[rows] / value
    if not np.isfinite(x0).all():
        return p, None
    free_mask = np.ones(p.n, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    keep = np.ones(p.m, dtype=bool)
    keep[rows] = False
    Afree = p.A[:, free].tocsc()
    bb = p.b - p.A @ x0
    remaining_counts = np.diff(Afree.tocsr().indptr)
    empty = (remaining_counts == 0) & polyhedral
    harmless = np.where(equality, np.abs(bb) <= 1e-13 * (1 + np.max(np.abs(p.b), initial=0.)), bb >= 0.)
    keep[empty & harmless] = False
    kept = np.flatnonzero(keep)
    cones = []
    offset = 0
    for c, width in zip(p.cones, widths):
        count = np.count_nonzero(keep[offset:offset + width])
        if count:
            cones.append(dict(type=c["type"], dim=count if c["type"] in ("zero", "nonnegative") else c["dim"]))
        offset += width
    reduced = type(p)(p.P[free][:, free].tocsc(), (p.q + p.P @ x0)[free],
                      Afree[kept].tocsc(), bb[kept], cones)

    def recover(result):
        if result is None:
            return None
        status = result["status"]
        out = dict(status=status)
        if "x" in result:
            x = x0.copy() if status == "solved" else np.zeros(p.n)
            x[free] = result["x"]
            out["x"] = x
        if "s" in result:
            s = bb.copy() if status == "solved" else np.zeros(p.m)
            s[equality] = 0.
            s[kept] = result["s"]
            out["s"] = s
        if "z" in result:
            z = np.zeros(p.m)
            z[kept] = result["z"]
            residual = p.at @ z
            if status == "solved":
                residual += p.P @ out["x"] + p.q
            z[rows] = -residual[fixed] / value
            out["z"] = z
        return out

    return reduced, recover


def obvious_certificate(p, cone):
    if not np.any(p.b):
        return None
    empty = np.diff(p.A_csr.indptr) == 0
    if not np.any(empty):
        return None
    z = np.zeros(p.m)
    ii = cone.zero[empty[cone.zero]]
    z[ii] = -np.sign(p.b[ii])
    ii = cone.pos[empty[cone.pos] & (p.b[cone.pos] < 0.)]
    z[ii] = 1.
    for d, ix in cone.soc:
        first = ix[:, 0]
        z[first[empty[first] & (p.b[first] < 0.)]] = 1.
        constant = np.all(empty[ix], axis=1)
        blocks = ix[constant]
        if len(blocks):
            v = p.b[blocks]
            radius = np.linalg.norm(v[:, 1:], axis=1)
            bad = radius > v[:, 0]
            blocks, v, radius = blocks[bad], v[bad], radius[bad]
            if len(blocks):
                sep = np.zeros_like(v)
                sep[:, 0] = 1.
                positive = radius > 0.
                sep[positive, 1:] = -v[positive, 1:] / radius[positive, None]
                z[blocks] += sep
    for d, ix in cone.psd:
        diag = ix[(np.arange(d) + 1) * (np.arange(d) + 2) // 2 - 1]
        z[diag[empty[diag] & (p.b[diag] < 0.)]] = 1.
    if len(cone.exp):
        coords = cone.exp[:, 1:].ravel()
        z[coords[empty[coords] & (p.b[coords] < 0.)]] = 1.
        blocks = cone.exp[np.all(empty[cone.exp], axis=1)]
        for ix in blocks:
            a, b, c = p.b[ix]
            if b > 0.:
                r = np.clip(a / b, -700., 700.)
            elif b == 0. and a > 0.:
                r = np.clip(2. + np.log(c) - np.log(a), -700., 700.) if c > 0. else 1.
            else:
                continue
            sep = np.array([-1., r - 1., np.exp(-r)]) if r >= 0. else np.array(
                [-np.exp(r), np.exp(r) * (r - 1.), 1.])
            sep /= max(1., np.max(np.abs(sep)))
            if p.b[ix] @ sep < 0.:
                z[ix] += sep
    if p.b @ z < -1e-8 * np.max(np.abs(p.b)) * np.max(np.abs(z), initial=0.):
        return dict(status="primal_infeasible", z=z)
    return None


def fixed_bounds(p):
    if not p.polyhedral:
        return p, None
    from solver import bound_data
    equality, csr, lower, upper, lr, ur, _ = bound_data(p)
    finite = np.isfinite(lower) & np.isfinite(upper)
    same = np.zeros(p.n, dtype=bool)
    magnitude = np.maximum(np.abs(lower[finite]), np.abs(upper[finite]))
    same[finite] = np.abs(upper[finite] - lower[finite]) <= 8 * np.spacing(magnitude)
    fixed = np.flatnonzero(same)
    if not len(fixed):
        return p, None
    x0 = np.zeros(p.n)
    x0[fixed] = .5 * lower[fixed] + .5 * upper[fixed]
    free_mask = np.ones(p.n, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    Afree = p.A[:, free].tocsc()
    bb = p.b - p.A @ x0
    empty = np.diff(Afree.tocsr().indptr) == 0
    tolerance = 1e-13 * (1 + np.abs(p.b))
    harmless = np.where(equality, np.abs(bb) <= tolerance, bb >= -tolerance)
    keep = np.flatnonzero(~(empty & harmless))
    mask = np.zeros(p.m, dtype=bool)
    mask[keep] = True
    cones, offset = [], 0
    for cone in p.cones:
        size = np.count_nonzero(mask[offset:offset + cone["dim"]])
        if size:
            cones.append(dict(type=cone["type"], dim=int(size)))
        offset += cone["dim"]
    reduced = type(p)(p.P[free][:, free].tocsc(), (p.q + p.P @ x0)[free],
                      Afree[keep].tocsc(), bb[keep], cones)

    def recover(result):
        if result is None:
            return None
        status = result["status"]
        out = dict(status=status)
        if "x" in result:
            x = x0.copy() if status == "solved" else np.zeros(p.n)
            x[free] = result["x"]
            out["x"] = x
        if "s" in result:
            s = np.maximum(bb, 0.) if status == "solved" else np.zeros(p.m)
            s[equality] = 0.
            s[keep] = result["s"]
            out["s"] = s
        if "z" in result:
            z = np.zeros(p.m)
            z[keep] = result["z"]
            gradient = p.at @ z
            if status == "solved":
                gradient += p.P @ out["x"] + p.q
            rows = np.where(gradient[fixed] >= 0., lr[fixed], ur[fixed])
            z[rows] -= gradient[fixed] / csr.data[csr.indptr[rows]]
            out["z"] = z
        return out

    return reduced, recover
