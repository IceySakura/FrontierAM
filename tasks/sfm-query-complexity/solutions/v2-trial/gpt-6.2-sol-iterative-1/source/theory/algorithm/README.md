# Overlapping cardinality-split algorithm

`./run.sh [--kappa KAPPA]` uses the same JSON-lines protocol as the
main program. Python 3 is sufficient. The executable uses the packaged
protocol implementation two directories above it.

`SplitSolver.approx` implements the projected greedy-chain routine in
Sections 4–5 of [THEORY.md](../THEORY.md). `bound` implements the
singleton restrictions of Section 3; `solve` brackets the split and
recurses. The default promised curvature ratio is 4096; the algorithm
calibrates the absolute curvature scale by four value queries. It uses
exact rational operations on the binary floats returned by the protocol.
Four optional warm chain updates precede the proved fixed-step schedule;
they use reverse pieces and convex combinations as in Section 4.
It can skip repeated identical-order iterations up to the next clipping
or order event; those steps only repeat a cached chain and a fixed update.

The exact theorem assumes an exact value oracle, the positive-curvature
promise with the specified ratio, and a sufficient query budget. The
experimental budgets are much smaller than the worst-case bound. On
interruption it returns the best original value so far, without asserting
an exact certificate. For undersized budgets, it uses a shorter watchdog
to avoid spending the wall limit on repeatedly cached steps. It also
terminates safely if an out-of-class or rounded oracle produces a
non-shrinking interval.
