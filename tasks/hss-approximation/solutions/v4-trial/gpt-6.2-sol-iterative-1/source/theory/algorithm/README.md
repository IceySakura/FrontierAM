# Factored raw panels and path regression

Run `./run.sh` here. It invokes the `--panels` entry point of the shared
solver and uses the same JSON protocol. If the budget allows, it uses the
parameters of the theorem. Otherwise, it lowers both panel widths and the
width of the final independent Gaussian regression test before any queries.

`./run.sh --wavelets` uses the two-round signed wavelet readout whenever
the budget can fit it. It otherwise uses the reduced Gaussian variant.
The program does not time-truncate either algorithm. Reduced parameters
are for compatibility with the evaluation budgets, not a new error bound.

`OPENBLAS_NUM_THREADS=1 python3 selftest.py` runs local synthetic oracles
on both readouts, tests exact recovery at the full widths, and reports
noise-relative squared errors for the full and reduced budgets.
