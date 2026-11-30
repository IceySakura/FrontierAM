"""Prepare only generic Python bytecode; no optimization instances are read."""
import pathlib
import py_compile

import numpy
from scipy import linalg, sparse
from scipy.optimize._highspy import _core
from scipy.sparse.linalg import splu

for source in pathlib.Path(__file__).parent.glob("*.py"):
    py_compile.compile(str(source), doraise=True)
