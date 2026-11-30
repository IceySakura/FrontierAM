import os

import numpy as np


if not os.environ.get("FULL_NUMPY_IMPORTS"):
    # SciPy's compatibility layer uses import-star and otherwise loads NumPy's
    # development/testing namespaces, which are irrelevant to numerical solving.
    unused = {"f2py", "testing", "polynomial", "ma", "ctypeslib", "char", "strings", "rec", "core"}
    np.__all__ = [name for name in np.__all__ if name not in unused]
