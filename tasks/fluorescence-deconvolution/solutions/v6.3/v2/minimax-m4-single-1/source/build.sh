#!/bin/sh
# Optional build step: nothing to compile, the solver is pure NumPy/SciPy.
# Just verify that the runtime dependencies are importable offline.
set -e
python3 -I -B -c "import numpy, scipy.fft; print('deps ok', numpy.__version__, scipy.__version__)"
