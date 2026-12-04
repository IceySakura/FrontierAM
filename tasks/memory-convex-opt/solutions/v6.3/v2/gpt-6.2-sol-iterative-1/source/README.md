# Memory-constrained convex optimizer

`solver.py` provides `init_state(d, T, M_bytes)` and
`step(d, T, M_bytes, t, f, g, state)`. The solver uses the preinstalled
NumPy and SciPy libraries. No build or downloads are needed. An oracle
reply is used only in the current step; the returned `bytes` is its
only persistent representation. All queries and outputs are in the
unit ball.

## Optimizer

The general engine is a restarted, accelerated fixed-plane smoother
with a supporting-plane model (`planar.py`). It samples near the
accelerated center, updates the gradient average, and projects the
corrected endpoint against a bounded model for a small positive level.
The two accelerated iterates are stored relative to the best measured
point. Cut intercepts are corrected when a measured value falls below
their prediction. The next query is computed from the serialized
iterates, so encoding the state cannot silently move the point to which
the following reply is attributed.

A few short displacement probes detect useful structure:

- For suitable piecewise-affine replies, packed Householder reflections
  retain previous directions while the solver attempts to satisfy new
  oracle equations. A level solver or a limited-memory recovery mode
  handles weak progress or low chart capacity.
- When a local elliptic-norm model passes checks on both values and
  gradients, two queries along its fitted axis recover the value and
  subgradient of an orthogonal affine remainder. After that optimization,
  a matrix-free conjugate-gradient iteration removes the norm component.
  The candidate is checked against the original oracle.

These choices depend on the measured values and subgradients, dimension,
and allocated budget. There is no instance metadata or learned
coordinate frame from outside the oracle.

In the elliptic branch, after a successful fit, write
`F(y + h*v) = C(y) + sqrt(Q(y + h*v))`, with `v` in the fitted norm
subspace. The difference of the squared norm terms at `y` and `y+h*v`
is known from the fit, and the difference of the norm terms is exactly
the difference of the two observed values. Their quotient gives the
sum of the norm terms and hence `C(y)`. Multiplying the two observed
gradients by their respective norm terms and differencing removes
the unknown norm center. This recovers the gradient of `C` after
subtracting the fitted matrix-vector product. Vanishing denominators
or implausible reconstructed values reject the reduction.

## State and arithmetic

The planar engine uses a 56-byte header, one double-precision incumbent,
two float32 displacements, and a float32 gradient sum only between
tiles. This costs `56 + 16*d` bytes before the optional sum. Each row
then takes 22 bytes of scalar information plus its direction code.
Two 12-bit entries occupy three bytes in the tight-memory encoding;
the subquadratic regime starts with 16-bit entries. The quadratic
profile can use five bytes for two 20-bit entries late in a run. The
row count is recomputed from the actual next-state layout whenever the
encoding or batch changes.

The other modes likewise subtract all fixed fields from the supplied
budget before computing their capacity. The largest fixed-only state
is the norm correction, with seven double-precision vectors plus
scalar fields; it is entered only when it fits. QR, the dual quadratic
solve, matrix-vector products, and the decoder are transient work.
There are no files, subprocesses, persistent objects, or network
access during optimization.

| Mode | Payload before retained directions | Per-direction payload |
| --- | ---: | --- |
| Planar | `56 + 16*d`, plus `4*d` for a partial batch | `22` bytes plus the packed direction |
| Level bundle | `32 + 20*d` | `22` bytes plus the direction |
| Explicit aggregate | `48 + 20*d` | `22` bytes plus the direction |
| Packed elimination | `32 + 12*d` | `4` bytes plus the packed tail of a reflection |
| Orthogonal sensing | `32 + 16*d` | `4` bytes plus the packed tail of a reflection |
| Inverse-shape recovery | `32 + 16*d` | `4` bytes plus the direction |

The dispatch tag and start time occupy three additional bytes on
ordinary routes. The short affine warm-up also reserves room for the
observed gradient fingerprints before allocating its inner bundle.
The norm branch reserves space for its chord model and pending reply
before allocating the inner solver. Its final norm correction takes
`56*d + 44` bytes including its tags.

## Theory and verification

[Theory](theory/THEORY.md) gives the worst-case guarantee for
ridge-hinge sums, the finite-bit algorithm, and the link to the tested
finite-budget choices. The guarantee uses a larger tile schedule than
the benchmark allows. `theory/algorithm/` is a standalone budgeted
implementation of the analyzed update.

The local commands supplied with the task are
`python3 /workspace/tools/local_eval.py /workspace/submission` and
`python3 /workspace/tools/lean_check.py`. The Lean project checks,
among other results, that the encoded run keeps all queries and its
output feasible. The final probabilistic accuracy theorem is stated in
Lean and proved in the write-up, not fully kernel checked.

The selected program scored 52.4/100 on public test 17, with all 48
cases passing. This is public feedback, not a held-out score.
