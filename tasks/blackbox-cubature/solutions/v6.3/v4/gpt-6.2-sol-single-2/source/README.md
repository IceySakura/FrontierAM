# Black-box cubature

`./run.sh` starts the JSON Lines solver using the installed Python, NumPy,
and SciPy. It uses one numerical-library thread and does not access the
network, sample data, or an oracle other than the values messages on stdin.

The solver probes lines for sharp interfaces. In two dimensions it uses
Gaussian cubature, with partitioning or a projected control variate when a
trace verifies the geometry. In higher dimensions it combines scrambled
Sobol points with regression control variates. Validation determines the
relative importance of polynomial, spectral, and low-rank terms. Verified
axis-aligned jumps can also be stratified, reducing the error on thin slabs.

The query ledger enforces the point budget and splits requests into batches
of at most 512 points. Model fits and diagnostic output are not part of the
stdout protocol.
