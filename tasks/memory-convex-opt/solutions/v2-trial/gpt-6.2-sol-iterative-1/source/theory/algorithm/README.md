# FPS budgeted stepper

This implements the fixed random plane, stratified tile addresses,
in-place gradient accumulation and projected accelerated update of
`../THEORY.md`. It only uses the installed NumPy and the standard
library. There is no call to the main solver.

The theoretical parameters are for an asymptotic worst-case guarantee,
not for 450 to 1000 oracle calls. We set `q=2` and choose
`K=floor((T-2)/4)` before the first batch. After all `K` batches it evaluates
the scheduled output once and keeps the best queried point. Any remaining
calls repeat that point. The first reply calibrates a fixed smoothing
radius and a curvature parameter. Those reduced parameters need not
satisfy the theorem's sufficient bounds, so the implementation makes
no worst-case accuracy claim at these budgets.

The plane and tile midpoints use 34-bit integer draws. The six stored
vectors are the two accelerated iterates, two fixed directions, tile
gradient sum, and best observed point. A 48-byte header stores scalar
parameters and the pending jitter; `48*d+48` bytes fit both task regimes.
All updates stay inside the unit ball. A fresh random draw is made locally
where needed; nothing from an oracle reply is retained outside `state`.
