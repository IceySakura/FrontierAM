# Black-box HSS approximation

Run `./run.sh`. There is no build step. The only nonstandard Python dependency
is the installed NumPy. The program uses the JSON-lines protocol on standard
input and output. It does not use sample files, instance identifiers, or
network resources. BLAS uses one thread and inherits the process CPU affinity.

The solver constructs nested bases bottom-up from block-nullified sketches.
Neighboring leaf probe frames can be made orthogonal to reduce local aliasing.
A symmetry test lets the solver use forward products for both sides when
appropriate. Couplings are estimated by matrix-free least squares; some
candidates also update the bases with regularized Gauss--Newton steps.
Oversampled candidates are recompressed by nested SVD and Frobenius fitting.

Measurements determine whether to try additional models for localized
operators (periodic probes and band fits), smooth near fields (offset
splines), or dense symmetric kernels (landmark columns and a radial proxy).
A small validation sketch and the measured constant direction select a
regularized mixture across tree levels. The output is always the specified
rank-`k` telescoping representation, not a dense proxy or an uncompressed
mixture.

To run the development sample check:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
```

The independent theory deliverable is `theory/THEORY.md`, with Lean source
and result cards in `theory/formal/`. The executable does not depend on Lean.
