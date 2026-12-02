"""Problem loading, cone bookkeeping and result writing (NPZ, schema_version=1)."""
import json
import os
import numpy as np

CONE_TYPES = ("zero", "nonnegative", "soc", "exponential", "psd")


class Block:
    __slots__ = ("kind", "dim", "start", "width", "order")

    def __init__(self, kind, dim, start):
        self.kind = kind
        self.dim = dim
        self.start = start
        self.width = dim * (dim + 1) // 2 if kind == "psd" else dim
        self.order = dim if kind == "psd" else 0


class Problem:
    def __init__(self, q, b, P, A, cones, offset=0.0, name=""):
        self.q = q
        self.b = b
        self.P = P
        self.A = A
        self.cones = cones
        self.offset = float(offset)
        self.name = name
        self.n = q.size
        self.m = b.size
        self.blocks = []
        row = 0
        for c in cones:
            blk = Block(c["type"], int(c["dim"]), row)
            self.blocks.append(blk)
            row += blk.width
        self.has_psd = any(blk.kind == "psd" for blk in self.blocks)
        self.has_exp = any(blk.kind == "exponential" for blk in self.blocks)
        self.has_soc = any(blk.kind == "soc" for blk in self.blocks)
        self.only_linear = not (self.has_psd or self.has_exp or self.has_soc)

    def rows_of(self, kind):
        out = []
        for blk in self.blocks:
            if blk.kind == kind:
                out.append(blk)
        return out


def load(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        q = np.ascontiguousarray(d["q"], dtype=np.float64)
        b = np.ascontiguousarray(d["b"], dtype=np.float64)
        P = (np.ascontiguousarray(d["P_data"], dtype=np.float64),
             np.ascontiguousarray(d["P_indices"], dtype=np.int32),
             np.ascontiguousarray(d["P_indptr"], dtype=np.int32))
        A = (np.ascontiguousarray(d["A_data"], dtype=np.float64),
             np.ascontiguousarray(d["A_indices"], dtype=np.int32),
             np.ascontiguousarray(d["A_indptr"], dtype=np.int32))
    return Problem(q, b, P, A, meta["cones"], meta.get("objective_offset", 0.0),
                   meta.get("name", ""))


def write(path, status, x=None, s=None, z=None, extra=None, n=0, m=0):
    """Write the result NPZ.  Vectors not supplied are filled with zeros of the
    correct length (the grader requires every present vector to have the right
    size, and always requires x of length n for `solved`)."""
    md = {"schema_version": 1, "status": status}
    if extra:
        md.update(extra)
    arrays = {"metadata_json": np.array(json.dumps(md, allow_nan=False))}
    if x is None:
        x = np.zeros(n)
    if s is None:
        s = np.zeros(m)
    if z is None:
        z = np.zeros(m)
    arrays["x"] = np.ascontiguousarray(x, dtype=np.float64)
    arrays["s"] = np.ascontiguousarray(s, dtype=np.float64)
    arrays["z"] = np.ascontiguousarray(z, dtype=np.float64)
    tmp = path + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
