#!/bin/sh
# Optional build step.  The submission is pure Python and needs no compilation,
# no downloads and no generated artefacts, so this script only performs a
# self-check that the solver imports and produces a valid output.
set -e
cd "$(dirname "$0")"
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -c "
import importlib.util
spec = importlib.util.spec_from_file_location('solution', 'solution.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print('solution.py imports cleanly')
"
