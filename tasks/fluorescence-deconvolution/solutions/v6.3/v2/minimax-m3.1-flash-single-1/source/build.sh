#!/bin/sh
# Optional offline build step.  Nothing has to be compiled: the solver only
# needs numpy and scipy, which are already present in the environment.
set -e
python3 - <<'PY'
import numpy, scipy.fft
print("numpy", numpy.__version__)
print("scipy.fft ok")
PY
