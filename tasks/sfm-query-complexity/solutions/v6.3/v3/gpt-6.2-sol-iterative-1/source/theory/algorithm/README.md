# Defect coarsening

`./run.sh` speaks the submission's JSON-lines protocol. It uses the common
cached oracle and the coarsening and envelope code in `../../defect.py`.

Starting from a short endpoint-marginal rank scan, the driver runs a
pre-budgeted number of full addition/deletion envelope rounds. Every
triple window runs coarsening to completion; there is no budget or
time interruption mid-round. `./run.sh --empty-windows` instead solves
one separation envelope from the empty set with pre-budgeted windows
and block cap four. Both modes return the best set seen by the value
oracle. `SFM_TRACE=1` logs round objectives and defects to stderr.

`check_theory.py` runs the synthetic experiments in `../THEORY.md`
without contacting an oracle server.

This is the windowed variant in `../THEORY.md`. Its real-RAM analysis uses
exact comparisons and independent uniform draws; the executable uses cached
float64 values, a fixed PRNG seed, and a scale-relative zero tolerance.
