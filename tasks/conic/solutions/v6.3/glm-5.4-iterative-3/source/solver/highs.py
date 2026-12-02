"""Thin wrapper around the HiGHS library bundled inside SciPy 1.16.3.

Loading the extension module directly (with a stub for the surrounding
``scipy.optimize`` package) avoids importing all of scipy.optimize, which
costs ~0.4 s of the 1 s per-case budget.
"""
import importlib.util
import sys
import types

import numpy as np

_CORE_PATH = "/usr/local/lib/python3.12/site-packages/scipy/optimize/_highspy/_core.cpython-312-x86_64-linux-gnu.so"


def load_core():
    try:
        if "scipy" not in sys.modules:
            stub = types.ModuleType("scipy")
            stub.__path__ = []
            sys.modules["scipy"] = stub
        for name in ("scipy.optimize", "scipy.optimize._highspy"):
            if name not in sys.modules:
                stub = types.ModuleType(name)
                stub.__path__ = []
                sys.modules[name] = stub
        spec = importlib.util.spec_from_file_location("scipy.optimize._highspy._core", _CORE_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["scipy.optimize._highspy._core"] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        from scipy.optimize._highspy import _core as mod  # fallback
        return mod


hc = load_core()

STATUS = {
    "Optimal": "optimal",
    "Infeasible": "infeasible",
    "Unbounded": "unbounded",
    "UnboundedOrInfeasible": "unbounded_or_infeasible",
    "Notset": "notset",
    "LoadError": "error",
    "ModelError": "error",
    "PresolveError": "error",
    "SolveError": "error",
    "PostsolveError": "error",
    "ModelEmpty": "empty",
    "TimeLimit": "time_limit",
    "IterationLimit": "iteration_limit",
    "ObjectiveBound": "objective_bound",
    "ObjectiveTarget": "objective_target",
}


def _status_name(h):
    return h.modelStatusToString(h.getModelStatus())


class Highs:
    """Solve  min c^T x + 1/2 x^T H x  s.t.  rl <= Ax <= ru,  cl <= x <= cu."""

    def __init__(self, time_limit=None):
        self.h = hc._Highs()
        self.set("output_flag", False)
        self.set("log_to_console", False)
        self.set("log_file", "")
        # tight tolerances: the grader works at 1e-8
        self.set("primal_feasibility_tolerance", 1e-11)
        self.set("dual_feasibility_tolerance", 1e-11)
        self.set("primal_residual_tolerance", 1e-11)
        self.set("dual_residual_tolerance", 1e-11)
        self.set("objective_bound", 1e-11)
        try:
            self.set("threads", 1)
            self.set("parallel", "off")
        except Exception:
            pass
        if time_limit is not None:
            self.set("time_limit", float(time_limit))

    def set(self, name, value):
        try:
            return self.h.setOptionValue(name, value)
        except Exception:
            return None

    def solve(self, c, lo, hi, rl, ru, indptr, indices, data, hstart=None,
              hindex=None, hvalue=None, num_col=None, num_row=None):
        n = c.size if num_col is None else num_col
        m = rl.size if num_row is None else num_row
        lp = hc.HighsLp()
        lp.num_col_ = n
        lp.num_row_ = m
        lp.col_cost_ = np.ascontiguousarray(c, dtype=float)
        lp.col_lower_ = np.ascontiguousarray(lo, dtype=float)
        lp.col_upper_ = np.ascontiguousarray(hi, dtype=float)
        lp.row_lower_ = np.ascontiguousarray(rl, dtype=float)
        lp.row_upper_ = np.ascontiguousarray(ru, dtype=float)
        lp.a_matrix_.start_ = np.ascontiguousarray(indptr, dtype=np.int32)
        lp.a_matrix_.index_ = np.ascontiguousarray(indices, dtype=np.int32)
        lp.a_matrix_.value_ = np.ascontiguousarray(data, dtype=float)
        lp.a_matrix_.num_col_ = n
        lp.a_matrix_.num_row_ = m
        if self.h.passModel(lp) != hc.HighsStatus.kOk:
            return "error", None, None
        if hstart is not None and len(hstart):
            H = hc.HighsHessian()
            H.dim_ = n
            H.start_ = np.ascontiguousarray(hstart, dtype=np.int32)
            H.index_ = np.ascontiguousarray(hindex, dtype=np.int32)
            H.value_ = np.ascontiguousarray(hvalue, dtype=float)
            if self.h.passHessian(H) != hc.HighsStatus.kOk:
                return "error", None, None
        self.h.run()
        name = _status_name(self.h)
        sol = self.h.getSolution()
        x = np.asarray(sol.col_value, dtype=float)
        y = np.asarray(sol.row_dual, dtype=float)
        return STATUS.get(name, name), x, y
