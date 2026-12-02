"""Dense/symmetric linear algebra helpers (numpy only)."""
import numpy as np

import scipy.linalg as _sla


def ldl_solve(M, rhs, reg=0.0):
    """Solve M y = rhs for symmetric quasi-definite M via LDL' (no pivoting).

    Returns (y, ok).  Adds reg*I on the first block only if needed.
    """
    n = M.shape[0]
    try:
        c, low = _sla.cho_factor(M, lower=True, check_finite=False)
    except Exception:
        try:
            c, low = _sla.ldl(M, lower=True, check_finite=False)
            # use lu fallback
        except Exception:
            return None, False
    try:
        y = _sla.cho_solve((c, low), rhs, check_finite=False)
        return y, True
    except Exception:
        return None, False


def sym_solve(M, rhs):
    """Solve a symmetric indefinite system with a robust fallback chain."""
    try:
        lu, piv = _sla.lu_factor(M, check_finite=False)
        return _sla.lu_solve((lu, piv), rhs, check_finite=False), True
    except Exception:
        pass
    try:
        return np.linalg.solve(M, rhs), True
    except Exception:
        return None, False


def norm_inf(v):
    return float(np.max(np.abs(v))) if v.size else 0.0


def norm2(v):
    return float(np.sqrt(v @ v)) if v.size else 0.0
