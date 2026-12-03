# HSS matrix approximation

Run `./run.sh` from this directory. It needs Python 3, NumPy and SciPy,
and talks to the matrix oracle over stdin/stdout. It needs no build,
network, external data, or writable submission directory.

At the tight budget the solver uses row-orthogonal leaf probes, with
orthogonal probe rows on adjacent leaves. It eliminates each node's
diagonal signal before taking a truncated SVD, and cross-fits the
diagonal corrections while reusing the products across the tree.
A second pass uses the first fit to reduce contamination in the
estimated off-diagonal covariances.

At the moderate budget the default schedule uses fresh products in
the current projected coordinates, using each batch for up to two
levels before reading the small final projected matrix directly.
A bilinear symmetry check enables single-sided products. For
symmetric matrices dominated by their leaf diagonals, the solver
fits and then recompresses a wider intermediate tree instead.

When an asymmetric pilot's off-diagonal response is smooth in the
index order, the moderate solver reads out learned coarse row and
column spaces and models their complement from the original sketches.
At tight budgets it instead fits the far interactions in local
polynomial coordinates. Routing uses measured responses, not IDs.

Preconditioned conjugate gradients fit coefficients jointly for fixed
bases. A final regularized fit adjusts both the bases and coefficients
using their local subspace coordinates. The iteration deadline leaves
time for encoding the result, and the oracle client checks the column
budget before each request.

The separately executable constructive method and its proof are
under `theory/`. Its separation of basis selection from diagonal
fitting motivated the two-level stages in this solver.
