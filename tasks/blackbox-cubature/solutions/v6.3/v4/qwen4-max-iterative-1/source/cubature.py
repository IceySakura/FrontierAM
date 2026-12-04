import json
import sys
import itertools
import numpy as np
from scipy.stats import qmc
from scipy.special import roots_legendre
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.optimize import minimize


def query(points):
    points = np.asarray(points, dtype=float)
    vals = []
    for start in range(0, len(points), 512):
        batch = points[start:start+512]
        print(json.dumps({"type": "query", "points": batch.tolist()}), flush=True)
        reply = json.loads(sys.stdin.readline())
        vals.extend(reply["values"])
    return np.asarray(vals, dtype=float)


def leg(x, k):
    t = 2.0*x - 1.0
    if k == 0:
        return np.ones(len(x))
    if k == 1:
        return t
    p0 = np.ones(len(x)); p1 = t
    for j in range(2, k+1):
        p0, p1 = p1, ((2*j-1)*t*p1 - (j-1)*p0)/j
    return p1


def gauss2(budget):
    n = int(np.sqrt(budget))
    while n*n > budget:
        n -= 1
    t, w = roots_legendre(n)
    t = (t+1.0)/2.0; w = w/2.0
    a, b = np.meshgrid(t, t, indexing="ij")
    X = np.column_stack([a.ravel(), b.ravel()])
    W = np.outer(w, w).ravel()
    y = query(X)
    return float(W @ y)


def poly_estimate(X, y, deg=6, pdeg=2, hinges=3, ridge=1e-2):
    N, d = X.shape
    cols = [np.ones(N)]; ints = [1.0]
    B = []
    ts = np.linspace(0.0, 1.0, 2**hinges+1)[1:-1] if hinges else []
    for j in range(d):
        x = X[:, j]
        bj = [np.ones(N)]
        for k in range(1, deg+1):
            bj.append(leg(x, k))
        for t in ts:
            bj.append(np.maximum(0.0, x-t))
            bj.append(np.maximum(0.0, t-x))
        B.append(np.array(bj).T)
        for k in range(1, B[j].shape[1]):
            cols.append(B[j][:, k])
            if k <= deg:
                ints.append(0.0)
            else:
                idx = k-deg-1
                t = ts[idx//2]
                ints.append((1.0-t)**2/2.0 if idx % 2 == 0 else t**2/2.0)
    for j in range(d):
        for k in range(j+1, d):
            for a in range(1, min(pdeg, deg)+1):
                for b in range(1, min(pdeg, deg)+1):
                    cols.append(B[j][:, a]*B[k][:, b])
                    ints.append(0.0)
    A = np.array(cols).T
    z = np.array(ints)
    norms = np.linalg.norm(A, axis=0)
    norms[norms < 1e-12] = 1.0
    A = A/norms
    z = z/norms
    beta = np.linalg.solve(A.T @ A + ridge*np.eye(A.shape[1]), A.T @ y)
    return float(z @ beta) + float(np.mean(y - A @ beta))


S5 = np.sqrt(5.0)
S3 = np.sqrt(3.0)

def kard(X, Y, ell):
    D = (X[:, None, :] - Y[None, :, :])/ell
    r = np.sqrt(np.sum(D*D, axis=2))
    s = S5*r
    return (1.0+s+s*s/3.0)*np.exp(-s)


def kard32(X, Y, ell):
    D = (X[:, None, :] - Y[None, :, :])/ell
    r = np.sqrt(np.sum(D*D, axis=2))
    s = S3*r
    return (1.0+s)*np.exp(-s)


def bq5(X, y, seed, nsub=256):
    N, d = X.shape
    ym = y.mean(); ys = y.std()+1e-12
    yn = (y-ym)/ys
    nsub = min(nsub, N)
    Xs = X[:nsub]; yns = yn[:nsub]
    def nll(p):
        ell = np.exp(p)
        K = kard(Xs, Xs, ell) + 1e-7*np.eye(nsub)
        try:
            c = cho_factor(K, lower=True, check_finite=False)
            alpha = cho_solve(c, yns, check_finite=False)
            return 0.5*yns@alpha + np.sum(np.log(np.diag(c[0])))
        except Exception:
            return 1e10
    res = minimize(nll, np.zeros(d), method="L-BFGS-B",
                   bounds=[(-3.0, 1.0)]*d,
                   options={"maxiter": 20, "ftol": 1e-4})
    ell = np.exp(res.x)
    K = kard(X, X, ell) + 1e-7*np.eye(N)
    Z = qmc.Sobol(d, scramble=True, seed=seed+100).random_base2(12)
    z = kard(X, Z, ell).mean(axis=1)
    c = cho_factor(K, lower=True, check_finite=False)
    alpha = cho_solve(c, yn, check_finite=False)
    return float(ym + ys*(z @ alpha))


def bq32(X, y, seed, nsub=512):
    N, d = X.shape
    ym = y.mean(); ys = y.std()+1e-12
    yn = (y-ym)/ys
    nsub = min(nsub, N)
    Xs = X[:nsub]; yns = yn[:nsub]
    def nll(p):
        ell = np.exp(p)
        K = kard32(Xs, Xs, ell) + 1e-7*np.eye(nsub)
        try:
            c = cho_factor(K, lower=True, check_finite=False)
            alpha = cho_solve(c, yns, check_finite=False)
            return 0.5*yns@alpha + np.sum(np.log(np.diag(c[0])))
        except Exception:
            return 1e10
    res = minimize(nll, np.zeros(d), method="L-BFGS-B",
                   bounds=[(-3.0, 1.0)]*d,
                   options={"maxiter": 20, "ftol": 1e-4})
    ell = np.exp(res.x)
    K = kard32(X, X, ell) + 1e-7*np.eye(N)
    Z = qmc.Sobol(d, scramble=True, seed=seed+100).random_base2(12)
    z = kard32(X, Z, ell).mean(axis=1)
    c = cho_factor(K, lower=True, check_finite=False)
    alpha = cho_solve(c, yn, check_finite=False)
    return float(ym + ys*(z @ alpha))


def mean_basis(X):
    N, d = X.shape
    cols = [np.ones(N)]; ints = [1.0]
    for j in range(d):
        cols.append(2.0*X[:, j]-1.0); ints.append(0.0)
    return np.array(cols).T, np.array(ints)


def bq5_universal(X, y, seed, nsub=512):
    N, d = X.shape
    ym = y.mean(); ys = y.std()+1e-12
    yn = (y-ym)/ys
    H, hz = mean_basis(X); p = H.shape[1]
    nsub = min(nsub, N)
    Xs = X[:nsub]; yns = yn[:nsub]; Hs = H[:nsub]
    def nll(pvec):
        ell = np.exp(pvec)
        K = kard(Xs, Xs, ell) + 1e-7*np.eye(nsub)
        A = np.block([[K, Hs], [Hs.T, np.zeros((p, p))]])
        try:
            sol = solve(A, np.concatenate([yns, np.zeros(p)]), assume_a="sym", check_finite=False)
            alpha = sol[:nsub]
            return 0.5*yns@alpha + np.sum(np.log(np.diag(cho_factor(K, lower=True, check_finite=False)[0])))
        except Exception:
            return 1e10
    res = minimize(nll, np.zeros(d), method="L-BFGS-B",
                   bounds=[(-3.0, 1.0)]*d,
                   options={"maxiter": 20, "ftol": 1e-4})
    ell = np.exp(res.x)
    K = kard(X, X, ell) + 1e-7*np.eye(N)
    Z = qmc.Sobol(d, scramble=True, seed=seed+100).random_base2(12)
    z = kard(X, Z, ell).mean(axis=1)
    A = np.block([[K, H], [H.T, np.zeros((p, p))]])
    sol = solve(A, np.concatenate([yn, np.zeros(p)]), assume_a="sym", check_finite=False)
    alpha = sol[:N]; beta = sol[N:]
    return float(ym + ys*(z @ alpha + hz @ beta))


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init["dimension"]); budget = int(init["budget"]); seed = int(init["seed"])
    if d == 2:
        est = gauss2(budget)
    elif d == 3:
        X = qmc.Sobol(d, scramble=True, seed=seed).random_base2(11)
        y = query(X)
        try:
            est = bq5_universal(X, y, seed, nsub=512)
        except Exception:
            est = poly_estimate(X, y)
    elif d == 5:
        X = qmc.Sobol(d, scramble=True, seed=seed).random_base2(11)
        y = query(X)
        try:
            est = 0.5*bq5(X, y, seed, nsub=512) + 0.5*poly_estimate(X, y)
        except Exception:
            est = poly_estimate(X, y)
    else:
        X = qmc.Sobol(d, scramble=True, seed=seed).random_base2(11)
        y = query(X)
        est = poly_estimate(X, y)
    print(json.dumps({"type": "result", "estimate": float(est)}), flush=True)


if __name__ == "__main__":
    main()
