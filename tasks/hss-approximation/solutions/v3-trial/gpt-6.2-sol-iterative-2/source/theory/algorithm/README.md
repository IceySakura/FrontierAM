# Checkpoint acquisition experiment

`./run.sh` reads the HSS JSON-line protocol. This directory is standalone
and requires only the installed NumPy and SciPy. `bundled.py` implements
the simultaneous virtual-front pass of Theorem 2, `coarse.py` implements
masked acquisition and signed readout, and `rounding.py` implements
the final binary recompression.

The driver uses the full theorem schedule (or its binary fallback) if
the budget permits. At benchmark budgets it chooses smaller outer and
inner working ranks and widths, but uses the same shared-front pass.
If that does not fit it tries a flat checkpoint schedule; an even smaller
budget uses a block-diagonal fit. The numerical budgeted variants do
not inherit the theorem's error constants. The expensive SDP branch is
not used for the benchmark parameters (`L <= 2*k`).

Run from the development container with:

```bash
python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm
```

With no oracle, run `python3 check.py` in this directory for the exact-HSS
and query-count regression test.
