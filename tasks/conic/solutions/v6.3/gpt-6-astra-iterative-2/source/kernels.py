"""Bindings for the small, locally built numerical kernels."""
import ctypes
import os
import numpy as np

_lib = None


def library():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libconicldl.so"))
        ip = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        dp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        bp = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
        ci, vp = ctypes.c_int, ctypes.c_void_p
        lib.ldl_create.argtypes = [ci, ip, ip]
        lib.ldl_create.restype = vp
        lib.ldl_destroy.argtypes = [vp]
        lib.ldl_numeric.argtypes = [vp, ip, ip, dp, dp, ctypes.c_double, ctypes.c_double]
        lib.ldl_numeric.restype = ci
        lib.ldl_solve.argtypes = [vp, dp]
        lib.ldl_nonzeros.argtypes = [vp]
        lib.ldl_nonzeros.restype = ci
        lib.affine_reduce.argtypes = [ci, ci, ip, ip, dp, dp, bp, ip, dp, dp, bp]
        lib.affine_reduce.restype = ci
        lib.affine_recover.argtypes = [ci, ci, ip, ip, dp, bp, dp, dp]
        lib.affine_recover.restype = ci
        lib.csc_multiply.argtypes = [ci, ci, ip, ip, dp, dp, dp, ci]
        lib.csc_rows.argtypes = [ci, ci, ip, ip, dp, ip, ip, dp]
        lib.csc_filter.argtypes = [ci, ip, ip, dp, ip, ip, ip, dp]
        lib.csc_filter.restype = ci
        lib.csc_transpose.argtypes = [ci, ci, ip, ip, dp, ip, ip, dp]
        lib.csc_transpose.restype = ci
        _lib = lib
    return _lib
