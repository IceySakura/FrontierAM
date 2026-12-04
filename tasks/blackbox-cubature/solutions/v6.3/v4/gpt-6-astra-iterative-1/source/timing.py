"""Bound optimization work, leaving time for the final linear solve and output."""
import time
import numpy as np
from scipy.optimize import minimize, OptimizeResult


deadline = float("inf")


def set_deadline(value):
    global deadline
    deadline = value


def bounded_minimize(fun, x0, *args, **kwargs):
    best_x = np.asarray(x0).copy()
    best_fun = float("inf")
    calls = 0

    class Finished(Exception):
        pass

    def wrapped(x):
        nonlocal best_x, best_fun, calls
        if calls and time.monotonic() >= deadline:
            raise Finished
        result = fun(x)
        calls += 1
        value = result[0] if isinstance(result, tuple) else result
        if np.isfinite(value) and value < best_fun:
            best_fun, best_x = float(value), np.asarray(x).copy()
        return result

    try:
        return minimize(wrapped, x0, *args, **kwargs)
    except Finished:
        return OptimizeResult(x=best_x, fun=best_fun, nit=calls, success=False,
                              message="optimization time allowance exhausted")
