# Coded cut sketches

Run `./run.sh` using the HSS JSON-line protocol. This program only needs
Python 3 and NumPy. The protocol client is included in this directory.

`cut_probe` draws block Gaussian factors and code matrices, queries
their product, and nullifies each local code. `build` learns the nested
left and right bases separately. `fit` uses the independent final
forward product to solve one least-squares problem per leaf, then
projects each set of sibling coefficients onto its left basis and
packs the telescoping output.

`schedule` uses the theorem's widths when the budget permits them,
and otherwise reduces the widths and uses the same reconstruction.
The Moore-Penrose fit is computed by a numerical SVD and is defined
even when the reduced sketch has fewer columns than design rows.
Missing basis vectors are filled by SVD completion or coordinates
at zero width. The theorem's error bound is for the full widths.
All probes are independent of the oracle's earlier replies.
Set `HSS_THEORY_SEED` to an integer for reproducible runs.

`python3 check_small.py` runs a synthetic exact HSS instance at the
theorem's full widths through the same stdin/stdout interface. It checks
the column count, telescoping reconstruction and numerical recovery.
