import ctypes as ct
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.special import ive


lib = ct.CDLL(str(Path(__file__).resolve().parent / "libsolver.so"))
ptr = ct.c_void_p
lib.solver_create.argtypes = [ct.c_int, ptr, ptr, ptr, ct.c_double]
lib.solver_create.restype = ptr
lib.solver_upper.argtypes = [ptr]
lib.solver_upper.restype = ct.c_double
lib.solver_null_residual.argtypes = [ptr]
lib.solver_null_residual.restype = ct.c_double
lib.solver_direct.argtypes = [ptr]
lib.solver_direct.restype = ct.c_int
lib.solver_solve.argtypes = [ptr, ptr, ptr, ptr, ct.c_int, ptr, ptr]
lib.solver_destroy.argtypes = [ptr]
lib.solver_krylov.argtypes = [ptr, ptr, ptr, ptr, ct.c_double, ct.c_double, ct.c_int]
lib.solver_krylov.restype = ct.c_int


def read_exact(length):
    data = bytearray(length)
    target = memoryview(data)
    while target:
        size = sys.stdin.buffer.readinto(target)
        if not size:
            raise EOFError("short protocol input")
        target = target[size:]
    return data


def array(length, dtype):
    return np.frombuffer(read_exact(length * np.dtype(dtype).itemsize), dtype=dtype)


def coefficients(z):
    if z == 0.0:
        return np.ones(1), np.ones(1), np.zeros(1), np.zeros(1)
    limit = max(24, int(np.sqrt(2.0 * z * 85.0) + 100))
    c = ive(np.arange(limit + 1), z)
    a = np.asarray(2 * c, dtype=np.float64)
    a[0] *= 0.5
    # Integrating exp(-s*z) I_k(s*z) gives a positive backward sum.
    al = np.asarray(a, dtype=np.longdouble)
    tail = np.cumsum(al[:0:-1], dtype=np.longdouble)[::-1]
    weighted = np.cumsum((np.arange(limit, 0, -1, dtype=np.longdouble)
                         * al[:0:-1]), dtype=np.longdouble)[::-1]
    s = np.zeros(limit + 1)
    s[0] = c[0] + c[1]
    ks = np.arange(1, limit, dtype=np.longdouble)
    s[1:limit] = (2 / np.longdouble(z)) * (weighted[1:] - ks * tail[1:])
    atail = np.zeros(limit + 1)
    stail = np.zeros(limit + 1)
    atail[:-1] = np.cumsum(a[:0:-1])[::-1]
    stail[:-1] = np.cumsum(s[:0:-1])[::-1]
    return a, s, atail, stail


def main():
    out = sys.stdout.buffer
    out.write(b"READY\n")
    out.flush()
    if read_exact(8) != b"FAMEXP2\n":
        raise ValueError("bad protocol magic")
    size, = struct.unpack("<I", read_exact(4))
    h = json.loads(read_exact(size))
    n, nz, t = h["n"], h["nnz"], h["t"]
    row = array(n + 1, "<u8")
    col = array(nz, "<u4")
    val = array(nz, "<f8")
    state = lib.solver_create(n, row.ctypes.data, col.ctypes.data, val.ctypes.data, t)
    upper = lib.solver_upper(state)
    null_residual = lib.solver_null_residual(state)
    direct = lib.solver_direct(state)
    a, s, atail, stail = coefficients(0.0 if direct or t == 0 else t * upper / 2)
    y = np.empty(n)
    use_krylov = not direct and t * upper > 1500
    for _ in range(h["requests"]):
        b0, b1 = array(n, "<f8"), array(n, "<f8")
        if direct or t == 0 or upper == 0:
            m = 0
        else:
            norm0, norm1 = np.linalg.norm(b0), np.linalg.norm(b1)
            mean = abs(np.sum(b0, dtype=np.longdouble)
                       + t * np.sum(b1, dtype=np.longdouble)) / n
            lower = max(0.0, float(mean - t * null_residual
                                   * (norm0 + 0.5 * t * norm1) / n))
            error = norm0 * atail + t * norm1 * stail
            acceptable = np.flatnonzero(error <= 0.02 * (h["atol"] + h["rtol"] * lower))
            m = int(acceptable[0]) if len(acceptable) else len(a) - 1
        success = 0
        if use_krylov:
            success = lib.solver_krylov(
                state, b0.ctypes.data, b1.ctypes.data, y.ctypes.data,
                h["rtol"], h["atol"], 64)
            if not success:
                use_krylov = False
        if not success:
            lib.solver_solve(state, b0.ctypes.data, b1.ctypes.data, y.ctypes.data,
                             m, a.ctypes.data, s.ctypes.data)
        if os.environ.get("SOLVER_STATS"):
            print(f"degree={m} krylov={success} eta={t * upper:.6g}", file=sys.stderr)
        out.write(y.tobytes())
        out.flush()
    lib.solver_destroy(state)
    os._exit(0)


if __name__ == "__main__":
    main()
