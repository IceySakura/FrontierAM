import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import fast_start
import numpy as np
from scipy import sparse

from problem import Problem, norm
from verify import check, svec


def write_input(path, p):
    arrays = {"q": p.q, "b": p.b}
    for prefix, matrix in (("P", p.P), ("A", p.A)):
        arrays.update({prefix + "_data": matrix.data, prefix + "_indices": matrix.indices,
                       prefix + "_indptr": matrix.indptr, prefix + "_shape": np.array(matrix.shape)})
    arrays["metadata_json"] = np.array(json.dumps({"schema_version": 1, "name": "generated",
        "cones": p.cones, "objective_offset": 0.0, "metadata": {}}))
    np.savez(path, **arrays)


def make(rng, kind, n, scale=1, quadratic=False):
    cones = [{"type": "zero", "dim": max(1, n // 4)},
             {"type": "nonnegative", "dim": n}]
    ss = [np.zeros(cones[0]["dim"])]
    zz = [rng.normal(size=cones[0]["dim"])]
    v = rng.uniform(.2, 2, size=n)
    active = rng.random(n) < .5
    ss.append(np.where(active, 0, v))
    zz.append(np.where(active, v, 0))
    if kind == "soc":
        for d in (3, 4, 7):
            u = rng.normal(size=d - 1)
            u /= np.linalg.norm(u)
            cones.append({"type": "soc", "dim": d})
            ss.append(rng.uniform(.2, 2) * np.r_[1, u])
            zz.append(rng.uniform(.2, 2) * np.r_[1, -u])
    elif kind == "exponential":
        for _ in range(4):
            u = rng.uniform(-2, 2)
            t, lam = rng.uniform(.2, 2), rng.uniform(.2, 2)
            cones.append({"type": "exponential", "dim": 3})
            ss.append(t * np.array([u, 1, np.exp(u)]))
            zz.append(lam * np.array([-1, u - 1, np.exp(-u)]))
    elif kind == "psd":
        for d in (3, 6):
            Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
            eig = rng.uniform(.2, 2, size=d)
            active = np.arange(d) < d // 2
            S = (Q * np.where(active, eig, 0)) @ Q.T
            Z = (Q * np.where(active, 0, eig)) @ Q.T
            cones.append({"type": "psd", "dim": d})
            ss.append(svec(S))
            zz.append(svec(Z))
    s, z = np.concatenate(ss), np.concatenate(zz)
    A = rng.normal(size=(len(s), n))
    A[rng.random(A.shape) < .4] = 0
    A *= scale
    x = rng.normal(size=n) / scale
    if quadratic:
        R = rng.normal(size=(n // 2 + 1, n))
        P = R.T @ R
    else:
        P = np.zeros((n, n))
    q, b = -P @ x - A.T @ z, A @ x + s
    return Problem(sparse.csc_matrix(P), q, sparse.csc_matrix(A), b, cones)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--limit", type=float, default=5)
    parser.add_argument("--directory")
    args = parser.parse_args()
    rng = np.random.default_rng(78143)
    root = Path(args.directory or tempfile.mkdtemp(prefix="conic-tests-", dir=os.environ.get("TMPDIR", "/tmp")))
    root.mkdir(parents=True, exist_ok=True)
    totals = {}
    here = Path(__file__).resolve().parent
    for i in range(args.count):
        kind = ("linear", "quadratic", "soc", "exponential", "psd")[i % 5]
        scale = (1, 1e-3, 1e3, 1e-6, 1e6)[i // 5 % 5]
        p = make(rng, kind, 12 + 5 * (i // 25), scale, kind == "quadratic")
        inp, out = root / f"{i}.input.npz", root / f"{i}.result.npz"
        write_input(inp, p)
        started = time.monotonic()
        status = "timeout"
        try:
            subprocess.run([str(here / "run.sh"), "--input", str(inp), "--output", str(out)],
                           check=True, timeout=args.limit, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            with np.load(out, allow_pickle=False) as f:
                r = json.loads(str(f["metadata_json"]))
                r.update({k: f[k] for k in ("x", "s", "z") if k in f})
            status = "passed" if check(p, r, 1e-8) else r["status"]
        except subprocess.TimeoutExpired:
            pass
        except Exception as e:
            status = type(e).__name__
        elapsed = time.monotonic() - started
        totals.setdefault(kind, {}).setdefault(status, 0)
        totals[kind][status] += 1
        print(i, kind, scale, status, round(elapsed, 3), flush=True)
    print(json.dumps(totals, indent=2))
    print("generated inputs:", root)


if __name__ == "__main__":
    main()
