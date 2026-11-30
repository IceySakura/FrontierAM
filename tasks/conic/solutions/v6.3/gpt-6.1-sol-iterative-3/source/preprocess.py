import math

import numpy as np
from scipy import linalg

from problem import Problem
from verify import check, cone_defect, smat, svec


def separator(v, kind, d):
    if kind == "soc":
        a = -v
        r = np.linalg.norm(a[1:])
        if r <= a[0]:
            return a
        if r <= -a[0]:
            return np.zeros(d)
        t = .5 * (r + a[0])
        return np.r_[t, a[1:] * (t / r)]
    if kind == "psd":
        e, V = linalg.eigh(smat(v, d), check_finite=False)
        return svec((V * np.maximum(-e, 0)) @ V.T)
    a, b, c = v
    if b < 0:
        return np.array([0.0, 1.0, 0.0])
    if c < 0:
        return np.array([0.0, 0.0, 1.0])
    if b > 0 and c > 0:
        L = math.log(c) - math.log(b)
        return np.array([-1.0, L - 1.0, b / c])
    if a > 0:
        w = min(1.0, a / (2 * max(c, 1e-300))) if c else 1.0
        return np.array([-1.0, max(0.0, -1.0 - math.log(w)), w])
    return np.zeros(3)


class Restore:
    def __init__(self, original, rows, signs, faces):
        self.original = original
        self.rows, self.signs, self.faces = rows, signs, faces

    def __call__(self, result):
        status = result["status"]
        if status == "unresolved":
            return result
        p = self.original
        out = {"status": status}
        if "x" in result:
            out["x"] = result["x"]
        if "s" in result:
            if status == "dual_infeasible":
                out["s"] = -p.A @ result["x"]
            else:
                s = p.b.copy()
                s[self.rows] = self.signs * result["s"]
                out["s"] = s
        if "z" in result:
            z = np.zeros(p.m)
            z[self.rows] = self.signs * result["z"]
            for kind, start, width in self.faces:
                if kind == "soc":
                    z[start] = np.linalg.norm(z[start + 1:start + width])
                else:
                    a, _, c = z[start:start + 3]
                    if a < 0:
                        if c > 0:
                            z[start + 1] = max(0.0, (-a) * (math.log(-a) - math.log(c) - 1.0))
                            z[start + 1] += 1e-12 * max(1.0, abs(a), abs(c))
                        else:
                            z[start + 1] = 1e9 * max(1.0, abs(a))
            out["z"] = z
        return out


def reduce(problem):
    rowcounts = np.diff(problem.A.tocsr().indptr)
    rows, signs, cones, faces = [], [], [], []
    changed = False

    def add(indices, kind, dim, multiplier=None):
        indices = np.asarray(indices, dtype=int)
        rows.extend(indices)
        signs.extend(np.ones(len(indices)) if multiplier is None else multiplier)
        if kind in ("zero", "nonnegative") and cones and cones[-1]["type"] == kind:
            cones[-1]["dim"] += dim
        else:
            cones.append({"type": kind, "dim": dim})

    start = 0
    for cone in problem.cones:
        kind, d = cone["type"], cone["dim"]
        width = d * (d + 1) // 2 if kind == "psd" else d
        indices = np.arange(start, start + width)
        b = problem.b[start:start + width]
        counts = rowcounts[start:start + width]
        if kind in ("zero", "nonnegative"):
            constant = counts == 0
            bad = constant & ((b != 0) if kind == "zero" else (b < 0))
            if bad.any():
                z = np.zeros(problem.m)
                z[indices[bad]] = -np.sign(b[bad]) if kind == "zero" else 1.0
                cert = {"status": "primal_infeasible", "z": z}
                if check(problem, cert):
                    return problem, None, cert
            removable = constant & ((b == 0) if kind == "zero" else (b >= 0))
            kept = indices[~removable]
            if len(kept):
                add(kept, kind, len(kept))
            changed |= removable.any()
        elif not counts.any():
            if cone_defect(b, [cone]) <= 1e-12:
                changed = True
            else:
                z = np.zeros(problem.m)
                z[indices] = separator(b, kind, d)
                cert = {"status": "primal_infeasible", "z": z}
                if check(problem, cert):
                    return problem, None, cert
                add(indices, kind, d)
        elif kind == "soc" and counts[0] == 0 and b[0] == 0:
            add(indices[1:], "zero", d - 1)
            faces.append((kind, start, width))
            changed = True
        elif kind == "exponential" and counts[1] == 0 and b[1] == 0:
            add(indices[[0, 2]], "nonnegative", 2, np.array([-1.0, 1.0]))
            faces.append((kind, start, width))
            changed = True
        else:
            add(indices, kind, d)
        start += width
    if not changed:
        return problem, None, None
    rows, signs = np.asarray(rows, dtype=int), np.asarray(signs, dtype=float)
    A = problem.A[rows, :].multiply(signs[:, None]).tocsc()
    reduced = Problem(problem.P, problem.q, A, problem.b[rows] * signs, cones)
    return reduced, Restore(problem, rows, signs, faces), None
