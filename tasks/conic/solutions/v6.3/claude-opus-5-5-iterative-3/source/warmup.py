"""Build-time warmup: imports everything the solver uses and solves tiny problems so that
bytecode for all modules is cached under PYTHONPYCACHEPREFIX."""
import os, sys, json, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solver

def tiny(path, cones, A, b, q, P=None):
    n = len(q)
    A = np.asarray(A, float)
    m = A.shape[0]
    def csc(M):
        M = np.asarray(M, float)
        data, ind, ptr = [], [], [0]
        for j in range(M.shape[1]):
            for i in range(M.shape[0]):
                if M[i, j] != 0:
                    data.append(M[i, j]); ind.append(i)
            ptr.append(len(data))
        return np.array(data), np.array(ind, np.int32), np.array(ptr, np.int32), np.array(M.shape)
    P = np.zeros((n, n)) if P is None else np.asarray(P, float)
    arr = {"q": np.asarray(q, float), "b": np.asarray(b, float)}
    for pre, M in (("P", P), ("A", A)):
        d, i, p, s = csc(M)
        arr[pre + "_data"], arr[pre + "_indices"], arr[pre + "_indptr"], arr[pre + "_shape"] = d, i, p, s
    arr["metadata_json"] = np.array(json.dumps({"schema_version": 1, "name": "w", "cones": cones,
                                                "objective_offset": 0.0, "metadata": {}}))
    np.savez_compressed(path, **arr)

d = tempfile.mkdtemp()
cases = [
    ([{"type": "zero", "dim": 1}, {"type": "nonnegative", "dim": 1}], [[0, 1], [-1, 0]], [0, -1], [-1, 0], [[2, 1], [1, 2]]),
    ([{"type": "soc", "dim": 2}], [[-1], [0]], [0, 1], [1], None),
    ([{"type": "exponential", "dim": 3}], [[0], [0], [-1]], [0, 1, 0], [1], None),
    ([{"type": "psd", "dim": 2}], [[-1], [0], [-1]], [0, 2 ** 0.5, 0], [1], None),
    ([{"type": "nonnegative", "dim": 2}], [[-1], [1]], [-1, 0], [1], None),
    ([{"type": "nonnegative", "dim": 1}], [[-1]], [0], [-1], None),
]
for k, (cones, A, b, q, P) in enumerate(cases):
    inp = os.path.join(d, "in%d.npz" % k)
    out = os.path.join(d, "out%d.npz" % k)
    tiny(inp, cones, A, b, q, P)
    solver.main(["--input", inp, "--output", out])
    with np.load(out) as r:
        print(json.loads(str(r["metadata_json"]))["status"])
