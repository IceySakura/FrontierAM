"""Direct NumPy-array access to the HiGHS implementation installed with SciPy."""
import glob
import importlib.util
import os
import sys
import numpy as np

_module = None


def module():
    global _module
    if _module is None:
        root = importlib.util.find_spec("scipy").submodule_search_locations[0]
        path = glob.glob(os.path.join(root, "optimize", "_highspy", "_core*.so"))[0]
        name = "scipy.optimize._highspy._core"
        if name in sys.modules:
            _module = sys.modules[name]
        else:
            spec = importlib.util.spec_from_file_location(name, path)
            _module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_module)
            sys.modules[name] = _module
    return _module


def run(n, m, ptr, ind, val, cost, lower, upper, col_lower=None, col_upper=None,
        hessian=None, method=None):
    h = module()
    solver = h._Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("threads", 1)
    solver.setOptionValue("parallel", "off")
    solver.setOptionValue("primal_feasibility_tolerance", 1e-9)
    solver.setOptionValue("dual_feasibility_tolerance", 1e-9)
    solver.setOptionValue("ipm_optimality_tolerance", 1e-11)
    solver.setOptionValue("small_matrix_value", 1e-12)
    lp_mode = method or os.environ.get("CONIC_LP", "auto")
    if hessian is None and (lp_mode == "ipm" or (lp_mode == "auto" and n > 500 and m > 200)):
        solver.setOptionValue("solver", "ipm")
        solver.setOptionValue("run_crossover", "off")
    if lp_mode == "simplex":
        solver.setOptionValue("solver", "simplex")
    if hessian is not None and n < 100:
        solver.setOptionValue("time_limit", .35)
    solver.passModel(n, m, len(val), 1, 1, 0., cost,
                     np.full(n, -np.inf) if col_lower is None else col_lower,
                     np.full(n, np.inf) if col_upper is None else col_upper,
                     lower, upper, ptr, ind, val, np.zeros(n, dtype=np.int32))
    if hessian is not None:
        hp, hi, hv = hessian
        solver.passHessian(n, len(hv), 1, hp, hi, hv)
    solver.run()
    return solver


def retry_simplex(solver):
    solver.clearSolver()
    solver.setOptionValue("solver", "simplex")
    solver.setOptionValue("presolve", "on")
    solver.setOptionValue("primal_feasibility_tolerance", 1e-10)
    solver.setOptionValue("dual_feasibility_tolerance", 1e-10)
    solver.run()
    return solver
