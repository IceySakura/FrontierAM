"""Hard-budget ctypes adapter for the vendored pcubature source."""

import ctypes
import math
from pathlib import Path

import numpy as np

CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.POINTER(ctypes.c_double),
)

def run_pcubature(oracle, dimension, limit):
    library = ctypes.CDLL(str(Path(__file__).with_name("libpcubature.so")))
    function = library.pcubature
    function.argtypes = [
        ctypes.c_uint, CALLBACK, ctypes.c_void_p, ctypes.c_uint,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    function.restype = ctypes.c_int
    errors = []

    @CALLBACK
    def callback(ndim, xptr, _data, _fdim, yptr):
        if oracle.used >= oracle.budget:
            return 1
        try:
            point = np.ctypeslib.as_array(xptr, shape=(ndim,)).copy()
            value = float(oracle.query(point[None, :])[0])
            if not math.isfinite(value):
                raise ValueError("non-finite oracle value")
            yptr[0] = value
            return 0
        except Exception as exc:
            errors.append(str(exc))
            return 1

    lower = (ctypes.c_double * dimension)(*([0.0] * dimension))
    upper = (ctypes.c_double * dimension)(*([1.0] * dimension))
    value = (ctypes.c_double * 1)()
    error = (ctypes.c_double * 1)()
    status = function(
        1, callback, None, dimension, lower, upper, limit,
        0.0, 0.0, 0, value, error,
    )
    estimate = float(value[0]) if math.isfinite(value[0]) else float("nan")
    return estimate, status, errors

