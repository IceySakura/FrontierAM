# Continuum estimation

`run.sh` reads `/workspace/inputs/input.json` and writes
`/workspace/result/output.json`.  Optional `INPUT OUTPUT` arguments are
supported for local checks.

The program normalizes the levels and values, estimates a leading asymptotic
order from the three finest points, and compares nearby power-ladder and
logarithmic-correction extrapolants.  Several correction spacings are tried,
with penalties that favor simpler integer-order models.  Model selection uses
scaled coefficient decay and stability under dropping the coarsest or finest
observation.  If the finest points are not power-like, a leave-one-out check
chooses between polynomial and rational extrapolation.  Only NumPy and SciPy
from the bundled runtime are used.

The shell wrapper forces single-threaded BLAS/OpenMP execution.
