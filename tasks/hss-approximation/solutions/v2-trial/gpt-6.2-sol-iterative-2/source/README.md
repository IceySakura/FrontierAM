# Black-box HSS approximation

Run `./run.sh` in the submission directory. The entry point reads one
JSON-lines oracle session on standard input and writes queries and the
final telescoping factors on standard output. It uses the installed
Python 3, NumPy and SciPy; there is no build step or network access.
The launcher keeps the numerical libraries single-threaded.

## Solver

1. Test for symmetry with one forward and one transpose product of
   the same random vector. When the products agree to numerical
   precision, tie the row and column bases and spend the remaining
   query budget on forward products.
2. Use broad sketches with orthogonal test rows over neighboring
   leaves. Estimate nested bases by local block nullification and
   SVD. In the tight regime, reserve a few columns for a selected
   sibling level, using the first estimate to choose the level and
   directions. In the moderate regime, probe the root scaling
   directions and orthogonal detail directions, with independent
   random signs on different nodes. These views also give an optional
   prior for ancestor-descendant coefficients.
3. At fixed bases, use CGLS on the saved observations to fit all
   sibling couplings and full leaf diagonals jointly. Refine the
   bases in local coordinates, with orthogonalization between passes.
   Consider wider HSS and localized residual candidates and recompress
   them in Frobenius norm. A small independent batch selects among
   these candidates. A damped Gauss-Newton pass and a short fit to
   all observations can polish the selected model.
4. Convert the orthogonal sibling-coupling factors to the required
   `D0`, `U`, `V`, `D` arrays. Optional refinement stops with time to
   spare; a valid baseline is kept as a numerical fallback.

Only column products count against the oracle quota. All fitting and
model selection use cached products. The dense scratch matrices
used by some recompression candidates are estimated models, not
entries of the unknown matrix. The solver does not use instance IDs,
family labels, sample data, or network resources.

## Verification

Run `python3 /workspace/tools/local_eval.py /workspace/submission` in
the development container to check the wire protocol, query counts and
sample losses. The independent theory submission is in
`theory/THEORY.md`, with its Lean project in `theory/formal`.
Check it using `python3 /workspace/tools/lean_check.py`.
