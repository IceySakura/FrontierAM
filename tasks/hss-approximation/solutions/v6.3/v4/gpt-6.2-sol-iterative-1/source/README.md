# HSS approximation from matvecs

Run `./run.sh` with the assignment's JSON-lines oracle protocol. The
solver uses Python 3, NumPy and SciPy from the offline image. It does not
compile or write files at runtime. BLAS is restricted to one thread.
The instance name is not used for numerical decisions.

## Numerical method

The general branch estimates nested row and column frames from
block-nulled panels, starting at the leaves. At large scales a
factored test can have a small local row space even for a large
physical block. At small scales a shared physical test can be
nulled directly on multiple blocks. The remaining levels reuse
the test in compressed coordinates. Basis formation takes place
in the child coordinates and keeps an orthonormal frame before
the final numerical refinement.

The program works with dense leaf blocks and directed sibling
couplings in the nested basis. When a wider intermediate rank is
used, the approximation is recompressed to rank `k`. In the moderate
regime, path-coordinate regression on the residual can improve the
recompression without querying again. A matrix-free least-squares
fit uses both observed actions to solve for leaf and sibling blocks.
For the moderate general branch a small holdout selects between
initial basis widths. A final damped basis-and-coefficient refinement
uses the same data, followed by mild shrinkage of weak sibling
coefficients. The sibling form is then converted to the required
telescoping arrays.

Some observed structures warrant other proxy models. The solver
tests symmetry by comparing responses at the same vectors, tests
locality with a spaced probe, and validates radial and smooth
frequency candidates from a few actual oracle columns. Where used,
these models are engineering choices, not extra assumptions on the
wire protocol or the theoretical guarantee.

The selected configuration scored 52.6 in public test 5 (48/48 cases
passed) and 51.5 on the 12 samples. These are program results, not the
held-out or combined theory score.

## Theory and tests

- [Theory](theory/THEORY.md): nonadaptive factored panels plus independent
  path regression, and a two-round variant with a signed wavelet readout.
  Both guarantee an absolute multiple of `L` times the optimal squared
  error with `O(kL)` queries. The improvements are in query rounds and
  readout structure, not depth-independent total query count or error.
- [Standalone implementation](theory/algorithm/README.md): `./run.sh
  --panels` from here or `theory/algorithm/run.sh`; add `--wavelets` for
  the two-round readout. Full theorem widths are used if they fit. The
  ablation `HSS_WAVELET=1 ./run.sh` activates the signed readout in the
  main solver where it fits the moderate query budget.
- Local protocol check: `python3 /workspace/tools/local_eval.py /workspace/submission`.
  For the standalone solver give `/workspace/submission/theory/algorithm`
  as the directory.
- Lean: `python3 /workspace/tools/lean_check.py`. The algebraic lemmas
  pass the comparator; the main expected-error theorem is stated, with
  its complete mathematical proof in the theory document.
