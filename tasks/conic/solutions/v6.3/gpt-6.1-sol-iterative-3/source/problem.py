import json

import numpy as np
from scipy import sparse


class Problem:
    def __init__(self, P, q, A, b, cones):
        self.P, self.q, self.A, self.b, self.cones = P, q, A, b, cones
        self.n, self.m = len(q), len(b)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["metadata_json"]))
            matrices = []
            for name in ("P", "A"):
                mat = sparse.csc_matrix(
                    (f[name + "_data"], f[name + "_indices"], f[name + "_indptr"]),
                    shape=tuple(f[name + "_shape"]),
                )
                mat.sum_duplicates()
                mat.eliminate_zeros()
                mat.sort_indices()
                matrices.append(mat)
            return cls(matrices[0], f["q"], matrices[1], f["b"], meta["cones"])


def norm(v):
    return float(np.max(np.abs(v), initial=0.0))


def save(path, result):
    meta = {"schema_version": 1, "status": result["status"]}
    arrays = {k: np.asarray(result[k], dtype=np.float64) for k in ("x", "s", "z") if k in result}
    arrays["metadata_json"] = np.array(json.dumps(meta, allow_nan=False))
    with open(path, "wb") as f:
        np.savez(f, **arrays)
