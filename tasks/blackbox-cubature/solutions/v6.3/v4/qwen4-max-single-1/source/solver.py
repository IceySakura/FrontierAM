import json
import sys
from itertools import combinations_with_replacement
from collections import Counter
import numpy as np
from numpy.polynomial.legendre import legval
from scipy.special import roots_legendre


def query(points):
    vals = []
    for s in range(0, len(points), 512):
        pts = points[s:s+512]
        print(json.dumps({"type": "query", "points": pts.tolist()}), flush=True)
        vals.extend(json.loads(sys.stdin.readline())["values"])
    return np.asarray(vals, dtype=float)


def gauss_tensor(d, n):
    x, w = roots_legendre(n)
    x = (x + 1) / 2
    w = w / 2
    grids = np.meshgrid(*([x] * d), indexing="ij")
    pts = np.column_stack([g.ravel() for g in grids])
    wg = np.meshgrid(*([w] * d), indexing="ij")
    weights = np.ones(len(pts))
    for g in wg:
        weights *= g.ravel()
    return pts, weights


def poly_corrected(x, y, max_degree=4, threshold=0.05, mode="less"):
    n, d = x.shape
    # Orthonormal Legendre columns with bounded total degree.
    P = [[legval(2*x[:, j]-1, np.eye(k+1)[-1]*np.sqrt(2*k+1))
          for k in range(max_degree+1)] for j in range(d)]
    cols = [np.ones(n)]
    for k in range(1, max_degree+1):
        for combo in combinations_with_replacement(range(d), k):
            cnt = Counter(combo)
            col = np.ones(n)
            for j, c in cnt.items():
                col = col * P[j][c]
            cols.append(col)
    A = np.column_stack(cols)
    G = A.T @ A
    G.flat[::len(G)+1] += 1e-8
    coef = np.linalg.solve(G, A.T @ y)
    res = y - A @ coef
    est = coef[0] + res.mean()
    sy = y.std()
    rr = res.std() / sy if sy > 0 else 1.0
    if (mode == "less" and rr < threshold) or (mode == "greater" and rr > threshold):
        return float(est)
    return float(y.mean())


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init["seed"])
    from qmcpy import Sobol
    n = min(budget, 2048)
    if d == 2 and budget >= 2025:
        pts, w = gauss_tensor(2, 45)
        vals = query(pts)
        est = float(w @ vals)
    else:
        x = Sobol(d, seed=seed, randomize="LMS DS")(n, warn=False)
        vals = query(x)
        if d == 3:
            try:
                est = poly_corrected(x, vals, max_degree=10, threshold=0.18, mode="greater")
            except Exception:
                est = float(np.mean(vals))
        elif d >= 5:
            try:
                est = poly_corrected(x, vals)
            except Exception:
                est = float(np.mean(vals))
        else:
            est = float(np.mean(vals))
    print(json.dumps({"type": "result", "estimate": est}), flush=True)


if __name__ == "__main__":
    main()
