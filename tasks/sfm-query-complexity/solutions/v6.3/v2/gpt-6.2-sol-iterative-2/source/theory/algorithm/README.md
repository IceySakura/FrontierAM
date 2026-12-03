# Half-max anchor minimization

Run `./run.sh` in this directory with the same JSON-lines protocol as the main
solver. It calls the shared budgeted oracle client. The program reads the
singleton values, uses each smallest still-unassigned vertex as an anchor,
and decodes its score row from pair queries. Vertices with scores greater than half
the row maximum join the anchor. The final batch tests all unions of the
recovered blocks.

On the promise in `../THEORY.md` with sufficient budget this is the exact
algorithm (cache hits only remove queries). As in the main protocol, the two
endpoints are known to be zero. If the budget runs out, it returns the lowest
value actually observed; if the block cap is reached early and there is
budget, it treats the remainder as one additional block. Neither fallback
asserts exactness outside the promise. Computations use the float64 oracle
values; the theorem is in the exact real-RAM model.

For a reproducible promised-input check, run `python3 check_small.py` in
this directory. It compares the wire-protocol result with exhaustive
minimization on small hidden-permuted weighted cuts and perturbed
higher-order functions, and checks the query bound.
