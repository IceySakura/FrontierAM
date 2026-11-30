import math

import numpy as np
from scipy import linalg, sparse

from verify import smat, svec


def socdet(v):
    r = np.linalg.norm(v[1:])
    return (v[0] - r) * (v[0] + r)


def jordan(a, b):
    return np.r_[a @ b, a[0] * b[1:] + b[0] * a[1:]]


def jordan_solve(a, b):
    t = (a[0] * b[0] - a[1:] @ b[1:]) / socdet(a)
    return np.r_[t, (b[1:] - a[1:] * t) / a[0]]


def soc_step(v, d):
    c = socdet(v)
    a = d[0] ** 2 - d[1:] @ d[1:]
    b = 2 * (v[0] * d[0] - v[1:] @ d[1:])
    step = 1.0
    if d[0] < 0:
        step = min(step, -v[0] / d[0])
    disc = b * b - 4 * a * c
    if a < 0 or (b < 0 and disc > 0):
        denom = -b + math.sqrt(max(0.0, disc))
        if denom > 0:
            step = min(step, 2 * c / denom)
    elif abs(a) < 1e-30 and b < 0:
        step = min(step, -c / b)
    return max(0.0, step)


def exp_inside(v, dual=False):
    if dual:
        a, b, c = -v[1], -v[0], math.e * v[2]
    else:
        a, b, c = v
    return (b > 0 and c > 0
            and b * (math.log(c) - math.log(b)) - a > 0)


def exp_barrier(z):
    a, b, c = z
    y = -a
    L = math.log(c) - math.log(y) + 1.0
    t = y * L + b
    dt = np.array([1.0 - L, 1.0, y / c])
    g = np.array([1.0 / y, 0.0, -1.0 / c]) - dt / t
    H = np.outer(dt, dt) / (t * t)
    H[0, 0] += 1.0 / (y * y) + 1.0 / (y * t)
    H[0, 2] += 1.0 / (c * t)
    H[2, 0] += 1.0 / (c * t)
    H[2, 2] += 1.0 / (c * c) + y / (c * c * t)
    return g, H


def exp_third(z, d):
    a, b, c = z
    da, db, dc = d
    y = -a
    L = math.log(c) - math.log(y) + 1.0
    t = y * L + b
    dt = np.array([1.0 - L, 1.0, y / c])
    t1 = dt @ d
    t2 = -da * da / y - 2 * da * dc / c - y * dc * dc / (c * c)
    dt1 = np.array([-da / y - dc / c, 0.0, -da / c - y * dc / (c * c)])
    dt2 = np.array([dc * dc / (c * c) - da * da / (y * y), 0.0,
                    2 * da * dc / (c * c) + 2 * y * dc * dc / (c ** 3)])
    value = -dt2 / t + (2 * dt1 * t1 + dt * t2) / (t * t) - 2 * dt * t1 * t1 / (t ** 3)
    value[0] += 2 * da * da / (y ** 3)
    value[2] -= 2 * dc * dc / (c ** 3)
    return value


class Cones:
    def __init__(self, cones, m):
        self.m = m
        self.blocks = []
        self.zero = np.zeros(m, dtype=bool)
        self.nonneg = np.zeros(m, dtype=bool)
        self.nu = 1
        self.has_psd = False
        self.has_exp = False
        start = 0
        for block in cones:
            kind, d = block["type"], block["dim"]
            width = d * (d + 1) // 2 if kind == "psd" else d
            sl = slice(start, start + width)
            item = {"type": kind, "d": d, "slice": sl, "start": start, "width": width}
            self.blocks.append(item)
            if kind == "zero":
                self.zero[sl] = True
            elif kind == "nonnegative":
                self.nonneg[sl] = True
                self.nu += d
            elif kind == "soc":
                self.nu += 1
            elif kind == "psd":
                self.nu += d
                self.has_psd = True
            else:
                self.nu += 3
                self.has_exp = True
            start += width
        self.other = [item for item in self.blocks if item["type"] not in ("zero", "nonnegative")]
        self.psd_blocks = [item for item in self.other if item["type"] == "psd"]
        self.exp_blocks = [item for item in self.other if item["type"] == "exponential"]
        self.exp_indices = np.array([np.arange(item["start"], item["start"] + 3)
                                    for item in self.exp_blocks], dtype=int).reshape(-1, 3)
        self.socgroups = []
        self.large_soc = [item for item in self.other if item["type"] == "soc" and item["d"] > 32]
        dimensions = sorted({item["d"] for item in self.other if item["type"] == "soc" and item["d"] <= 32})
        for d in dimensions:
            items = [item for item in self.other if item["type"] == "soc" and item["d"] == d]
            indices = np.array([np.arange(item["start"], item["start"] + d) for item in items])
            self.socgroups.append({"d": d, "items": items, "indices": indices,
                                  "J": np.diag(np.r_[1.0, -np.ones(d - 1)])})
        self.sparse_blocks = [item for item in self.other if item["type"] != "psd"
                              and item not in self.large_soc]
        ii, jj = [], []
        for item in self.sparse_blocks:
            inds = np.arange(item["start"], item["start"] + item["width"])
            ii.append(np.repeat(inds, len(inds)))
            jj.append(np.tile(inds, len(inds)))
        self.hi = np.concatenate(ii) if ii else np.empty(0, dtype=int)
        self.hj = np.concatenate(jj) if jj else np.empty(0, dtype=int)
        self.di = np.flatnonzero(self.nonneg)

    def initial(self):
        s, z = np.zeros(self.m), np.zeros(self.m)
        s[self.nonneg] = 1.0
        z[self.nonneg] = 1.0
        for item in self.other:
            sl, kind = item["slice"], item["type"]
            if kind == "soc":
                s[sl.start] = z[sl.start] = 1.0
            elif kind == "exponential":
                s[sl] = [-1.0, 1.0, 2.0]
                z[sl] = [-1.0, 0.0, 1.0]
            else:
                e = svec(np.eye(item["d"]))
                s[sl] = z[sl] = e
        return s, z

    def update(self, s, z, mu):
        self.hdiag = s[self.nonneg] / z[self.nonneg]
        for group in self.socgroups:
            indices, J = group["indices"], group["J"]
            si, zi = s[indices], z[indices]
            sn, zn = np.linalg.norm(si[:, 1:], axis=1), np.linalg.norm(zi[:, 1:], axis=1)
            sd = np.sqrt((si[:, 0] - sn) * (si[:, 0] + sn))
            zd = np.sqrt((zi[:, 0] - zn) * (zi[:, 0] + zn))
            sb, zb = si / sd[:, None], zi / zd[:, None]
            gamma = np.sqrt((1 + np.einsum("ij,ij->i", sb, zb)) / 2)
            v = sb + zb @ J
            v /= 2 * gamma[:, None]
            v[:, 0] += 1
            v /= np.sqrt(2 * v[:, 0])[:, None]
            beta = np.sqrt(sd / zd)
            W = beta[:, None, None] * (2 * v[:, :, None] * v[:, None, :] - J)
            jv = v @ J
            Wi = (2 * jv[:, :, None] * jv[:, None, :] - J) / beta[:, None, None]
            H, Hi = W @ W, Wi @ Wi
            lam = np.einsum("ijk,ik->ij", W, zi)
            group.update(W=W, Wi=Wi, H=H, Hi=Hi, lam=lam)
            for j, item in enumerate(group["items"]):
                item["H"], item["Hi"] = H[j], Hi[j]
        for item in self.large_soc:
            sl = item["slice"]
            si, zi = s[sl], z[sl]
            sd, zd = math.sqrt(socdet(si)), math.sqrt(socdet(zi))
            sb, zb = si / sd, zi / zd
            gamma = math.sqrt((1 + sb @ zb) / 2)
            w = sb.copy()
            w[0] += zb[0]
            w[1:] -= zb[1:]
            w /= 2 * gamma
            v = w.copy()
            v[0] += 1
            v /= math.sqrt(2 * v[0])
            jv = v.copy()
            jv[1:] *= -1
            beta = math.sqrt(sd / zd)
            jz = zi.copy()
            jz[1:] *= -1
            lam = beta * (2 * v * (v @ zi) - jz)
            item.update(beta=beta, w=w, v=v, jv=jv, lam=lam)
        if self.has_exp:
            zi = z[self.exp_indices]
            y, b, c = -zi[:, 0], zi[:, 1], zi[:, 2]
            L = np.log(c) - np.log(y) + 1
            t = y * L + b
            dt = np.column_stack((1 - L, np.ones(len(y)), y / c))
            g = np.column_stack((1 / y, np.zeros(len(y)), -1 / c)) - dt / t[:, None]
            H = dt[:, :, None] * dt[:, None, :] / (t * t)[:, None, None]
            H[:, 0, 0] += 1 / (y * y) + 1 / (y * t)
            H[:, 0, 2] += 1 / (c * t)
            H[:, 2, 0] += 1 / (c * t)
            H[:, 2, 2] += 1 / (c * c) + y / (c * c * t)
            H *= mu
            sc = np.sqrt(np.diagonal(H, axis1=1, axis2=2))
            corr = H / (sc[:, :, None] * sc[:, None, :])
            eig, V = np.linalg.eigh(corr)
            eig = np.maximum(eig, np.maximum(1e-13, eig[:, -1:] * 1e-13))
            H = ((V * eig[:, None, :]) @ V.transpose(0, 2, 1)) * (sc[:, :, None] * sc[:, None, :])
            Hi = ((V / eig[:, None, :]) @ V.transpose(0, 2, 1)) / (sc[:, :, None] * sc[:, None, :])
            self.exp_g, self.exp_H, self.exp_Hi = g, H, Hi
            for j, item in enumerate(self.exp_blocks):
                item.update(g=g[j], H=H[j], Hi=Hi[j], z=zi[j].copy())
        for item in self.psd_blocks:
            sl, kind = item["slice"], item["type"]
            si, zi = s[sl], z[sl]
            if kind == "soc":
                continue
            elif kind == "exponential":
                g, h = exp_barrier(zi)
                H = mu * h
                sc = np.sqrt(np.diag(H))
                corr = H / (sc[:, None] * sc[None, :])
                eig, V = linalg.eigh(corr, check_finite=False)
                eig = np.maximum(eig, max(1e-13, eig[-1] * 1e-13))
                H = ((V * eig) @ V.T) * (sc[:, None] * sc[None, :])
                Hi = ((V / eig) @ V.T) / (sc[:, None] * sc[None, :])
                item.update(g=g, H=H, Hi=Hi, z=zi.copy())
            else:
                d = item["d"]
                S, Z = smat(si, d), smat(zi, d)
                L = linalg.cholesky(S, lower=True, check_finite=False)
                e, V = linalg.eigh(L.T @ Z @ L, check_finite=False)
                if e[0] <= 0:
                    e = np.maximum(e, max(e[-1] * 1e-16, 1e-300))
                R = (L @ V) * e ** (-0.25)
                Ri = linalg.inv(R, check_finite=False)
                T, Ti = R @ R.T, Ri.T @ Ri
                item.update(R=R, Ri=Ri, T=T, Ti=Ti, lam=np.sqrt(e), S=S, Z=Z, L=L)

    def sparse_hessian(self, inverse=False, include_psd=False):
        data = [item["Hi" if inverse else "H"].ravel() for item in self.sparse_blocks]
        data = np.concatenate(data) if data else np.empty(0)
        diagonal = 1.0 / self.hdiag if inverse else self.hdiag
        result = sparse.coo_matrix((np.r_[data, diagonal],
                                  (np.r_[self.hi, self.di], np.r_[self.hj, self.di])),
                                 shape=(self.m, self.m)).tocsc()
        if self.large_soc:
            inds, values = [], []
            for item in self.large_soc:
                ii = np.arange(item["start"], item["start"] + item["width"])
                value = item["beta"] ** (-2 if inverse else 2)
                vv = np.full(item["width"], value)
                vv[0] *= -1
                inds.append(ii)
                values.append(vv)
            inds = np.concatenate(inds)
            result += sparse.coo_matrix((np.concatenate(values), (inds, inds)),
                                        shape=(self.m, self.m)).tocsc()
        if include_psd:
            for item in self.other:
                if item["type"] != "psd":
                    continue
                d = item["d"]
                T = item["Ti" if inverse else "T"]
                i = np.concatenate([np.arange(j + 1) for j in range(d)])
                j = np.repeat(np.arange(d), np.arange(1, d + 1))
                f = np.where(i == j, math.sqrt(.5), 1.0)
                H = (T[i[:, None], i[None, :]] * T[j[:, None], j[None, :]]
                     + T[i[:, None], j[None, :]] * T[j[:, None], i[None, :]])
                H *= f[:, None] * f[None, :]
                inds = np.arange(item["start"], item["start"] + item["width"])
                block = sparse.coo_matrix((H.ravel(),
                    (np.repeat(inds, len(inds)), np.tile(inds, len(inds)))),
                    shape=(self.m, self.m)).tocsc()
                result += block
        return result

    def apply(self, v, inverse=False):
        out = np.zeros_like(v)
        if inverse:
            out[self.nonneg] = v[self.nonneg] / self.hdiag
        else:
            out[self.nonneg] = v[self.nonneg] * self.hdiag
        for item in self.psd_blocks:
            sl = item["slice"]
            if item["type"] == "soc":
                continue
            if item["type"] == "psd":
                T = item["Ti" if inverse else "T"]
                out[sl] = svec(T @ smat(v[sl], item["d"]) @ T)
            else:
                out[sl] = item["Hi" if inverse else "H"] @ v[sl]
        if self.has_exp:
            out[self.exp_indices] = np.einsum("ijk,ik->ij",
                self.exp_Hi if inverse else self.exp_H, v[self.exp_indices])
        for group in self.socgroups:
            indices = group["indices"]
            out[indices] = np.einsum("ijk,ik->ij", group["Hi" if inverse else "H"], v[indices])
        for item in self.large_soc:
            sl, w, beta = item["slice"], item["w"].copy(), item["beta"]
            jx = v[sl].copy()
            jx[1:] *= -1
            if inverse:
                w[1:] *= -1
            out[sl] = beta ** (-2 if inverse else 2) * (2 * w * (w @ v[sl]) - jx)
        return out

    def corrector(self, s, z, mu_target, ds=None, dz=None, mu=None, exp_correction=0):
        out = -s.copy()
        out[self.nonneg] += mu_target / z[self.nonneg]
        if ds is not None:
            out[self.nonneg] -= ds[self.nonneg] * dz[self.nonneg] / z[self.nonneg]
        for group in self.socgroups:
            indices, lam = group["indices"], group["lam"]
            rhs = np.zeros_like(lam)
            rhs[:, 0] = mu_target
            if ds is not None:
                da = np.einsum("ijk,ik->ij", group["Wi"], ds[indices])
                db = np.einsum("ijk,ik->ij", group["W"], dz[indices])
                rhs[:, 0] -= np.einsum("ij,ij->i", da, db)
                rhs[:, 1:] -= da[:, :1] * db[:, 1:] + db[:, :1] * da[:, 1:]
            ln = np.linalg.norm(lam[:, 1:], axis=1)
            t = (lam[:, 0] * rhs[:, 0] - np.einsum("ij,ij->i", lam[:, 1:], rhs[:, 1:]))
            t /= (lam[:, 0] - ln) * (lam[:, 0] + ln)
            sol = np.empty_like(rhs)
            sol[:, 0] = t
            sol[:, 1:] = (rhs[:, 1:] - lam[:, 1:] * t[:, None]) / lam[:, :1]
            out[indices] += np.einsum("ijk,ik->ij", group["W"], sol)
        for item in self.large_soc:
            sl, v, jv, beta = item["slice"], item["v"], item["jv"], item["beta"]
            rhs = np.zeros(item["d"])
            rhs[0] = mu_target
            if ds is not None:
                jds, jdz = ds[sl].copy(), dz[sl].copy()
                jds[1:] *= -1
                jdz[1:] *= -1
                da = (2 * jv * (jv @ ds[sl]) - jds) / beta
                db = beta * (2 * v * (v @ dz[sl]) - jdz)
                rhs -= jordan(da, db)
            sol = jordan_solve(item["lam"], rhs)
            jsol = sol.copy()
            jsol[1:] *= -1
            out[sl] += beta * (2 * v * (v @ sol) - jsol)
        if self.has_exp:
            out[self.exp_indices] -= mu_target * self.exp_g
            if ds is not None and exp_correction:
                for item in self.exp_blocks:
                    sl = item["slice"]
                    out[sl] -= exp_correction * mu * exp_third(item["z"], dz[sl])
        for item in self.psd_blocks:
            sl, kind = item["slice"], item["type"]
            if kind == "soc":
                continue
            elif kind == "exponential":
                out[sl] -= mu_target * item["g"]
                if ds is not None and exp_correction:
                    out[sl] -= exp_correction * mu * exp_third(item["z"], dz[sl])
            else:
                d, R, Ri, lam = item["d"], item["R"], item["Ri"], item["lam"]
                rhs = np.eye(d) * mu_target
                if ds is not None:
                    da = Ri @ smat(ds[sl], d) @ Ri.T
                    db = R.T @ smat(dz[sl], d) @ R
                    rhs -= .5 * (da @ db + db @ da)
                X = 2 * rhs / (lam[:, None] + lam[None, :])
                out[sl] += svec(R @ X @ R.T)
        return out

    def step(self, s, z, ds, dz, tau, kappa, dt, dk):
        alpha = 1.0
        for value, direction in ((tau, dt), (kappa, dk)):
            if direction < 0:
                alpha = min(alpha, -value / direction)
        for v, d in ((s, ds), (z, dz)):
            nn, nd = v[self.nonneg], d[self.nonneg]
            mask = nd < 0
            if mask.any():
                alpha = min(alpha, float(np.min(-nn[mask] / nd[mask])))
        for group in self.socgroups:
            indices = group["indices"]
            for v, direction in ((s[indices], ds[indices]), (z[indices], dz[indices])):
                vn = np.linalg.norm(v[:, 1:], axis=1)
                cc = (v[:, 0] - vn) * (v[:, 0] + vn)
                aa = direction[:, 0] ** 2 - np.einsum("ij,ij->i", direction[:, 1:], direction[:, 1:])
                bb = 2 * (v[:, 0] * direction[:, 0] - np.einsum("ij,ij->i", v[:, 1:], direction[:, 1:]))
                disc = bb * bb - 4 * aa * cc
                mask = (aa < 0) | ((bb < 0) & (disc > 0))
                denom = -bb[mask] + np.sqrt(np.maximum(0, disc[mask]))
                if mask.any():
                    valid = denom > 0
                    if valid.any():
                        alpha = min(alpha, float(np.min(2 * cc[mask][valid] / denom[valid])))
                mask = direction[:, 0] < 0
                if mask.any():
                    alpha = min(alpha, float(np.min(-v[mask, 0] / direction[mask, 0])))
        for item in self.large_soc:
            sl = item["slice"]
            alpha = min(alpha, soc_step(s[sl], ds[sl]), soc_step(z[sl], dz[sl]))
        for item in self.psd_blocks:
            kind, sl = item["type"], item["slice"]
            if kind == "soc":
                continue
            elif kind == "psd":
                for v, dv in ((s[sl], ds[sl]), (z[sl], dz[sl])):
                    L = linalg.cholesky(smat(v, item["d"]), lower=True, check_finite=False)
                    tmp = linalg.solve_triangular(L, smat(dv, item["d"]), lower=True, check_finite=False)
                    scaled = linalg.solve_triangular(L, tmp.T, lower=True, check_finite=False)
                    eig = linalg.eigh(scaled, subset_by_index=[0, 0], eigvals_only=True, check_finite=False)[0]
                    if eig < 0:
                        alpha = min(alpha, -1.0 / eig)
        alpha = max(0.0, min(1.0, alpha))
        if self.has_exp:
            for _ in range(70):
                ss = s[self.exp_indices] + alpha * ds[self.exp_indices]
                zz = z[self.exp_indices] + alpha * dz[self.exp_indices]
                a, b, cc = ss[:, 0], ss[:, 1], ss[:, 2]
                u, v, w = -zz[:, 1], -zz[:, 0], np.e * zz[:, 2]
                if (np.all(b > 0) and np.all(cc > 0) and np.all(v > 0) and np.all(w > 0)
                        and np.all(b * (np.log(cc) - np.log(b)) - a > 0)
                        and np.all(v * (np.log(w) - np.log(v)) - u > 0)):
                    break
                alpha *= .8
        return alpha
