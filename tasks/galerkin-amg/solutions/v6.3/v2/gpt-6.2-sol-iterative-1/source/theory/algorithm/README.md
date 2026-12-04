# Heaviest-root variant

After building the main submission, run `./run.sh input.npz output.npz` here.
This uses `root_hierarchy` in `../../solve.py` and `heaviest_roots` in
`../../kernels.cpp`. The exact single-step root sequence is one of the
candidates, and other candidates compose two or more consecutive root
transfers to save cycle work. Each candidate is built to completion to
the requested bottom size before exact work is checked. All transfers
are root maps; no fitting, dense spectral transfer, or matrix sparsification
is used in this variant. The cycle applies C-before-F SSOR. The selection
among feasible full hierarchies and sweep counts uses a Ritz estimate.
