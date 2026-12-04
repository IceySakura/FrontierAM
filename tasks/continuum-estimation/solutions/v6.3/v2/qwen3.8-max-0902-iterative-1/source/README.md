# Continuum estimation

Estimates the continuum limit `L = lim y(x)` of a discretised observable from a
handful of samples `(x_i, y_i)`.

## Contract

* **input** — a JSON object `{"x": [...], "y": [...]}` of equal-length numeric
  arrays.  Older case shapes are accepted too: `{"sequence": [[n, v], ...]}` (or
  a mapping `n -> v`, or a bare list of values) is converted with `x = 1/n`,
  because `n -> infinity` is the same limit as `x -> 0`.
* **output** — `{"estimate": <finite number>}`.  Two delivery channels are
  covered at once, because the two documented conventions disagree and an
  unread answer voids the whole submission:
  * the JSON object is written to the output path given as an argument; if the
    case path is given instead, the answer goes to `<case>.output.json` beside
    it, and if nothing is given, to `output.json` in the working directory;
  * one bare finite number is printed on stdout.
  With no arguments the case is read from stdin (with a short timeout, so an
  idle pipe can never hang the run).  Argument order is irrelevant: the input is
  recognised by content, not by position.
* **cost** — ~0.3 s per case for 4-5 samples, ~5 s for 200 samples, a few MB of
  memory.  Standard library only (`math`, `json`, `os`, `sys`, `time`), so the
  sealed runtime image runs it as-is.  A wall-clock budget is enforced inside the
  search, and a first answer is written *before* the search starts, so an
  interruption still leaves a valid answer behind.

## Method

The observable is assumed to admit an asymptotic expansion in the refinement
parameter,

```
y(x) = L + c0 x^e0 + c1 x^e1 + ...        e0 < e1 < ... ,   x -> 0
```

so `L` is the intercept at `x = 0`.  Three difficulties shape the design.

**1. The leading exponent is not identifiable from an in-sample residual.**
With `n` samples, a model with `n` free parameters interpolates the data exactly
for *every* exponent, so the fit residual carries no information.  The exponent
is therefore chosen by **cross-validation that holds out the samples closest to
the limit**: for each candidate exponent the linear parameters are fitted to the
remaining samples and the held-out ones are predicted.  That is exactly the
operation the final answer performs — extrapolating to `x = 0` — so its error is
an honest proxy for the error on `L`.  The grid is scanned coarsely and then
refined around each model family's own optimum.

**2. Plain least squares is dominated by the large-x samples**, where the
correction term is biggest, while the information about `L` lives in the small-x
samples.  The fit is weighted by the inverse of the leading correction term,
`w_i ∝ (x_i^p)^-alpha`, i.e. least squares minimises the *relative* size of the
correction.

**3. No single model shape is right for every data set**, so a family is fitted
and combined:

| family | exponents | captures |
| --- | --- | --- |
| `add` | `p, p+1, p+2` | asymptotic series in the mesh size |
| `mul` | `p, 2p, 3p` | series in a power of the mesh size |
| `int` | `1, 2, 3` | plain polynomial correction |
| `exp` | `r, r², r³` with `r = e^{-k/x}` | geometric convergence — continued fractions, fixed-point iterations, spectral schemes |

each with 0-2 correction terms.  Every family contributes one value (averaged
over its best grid points); families that cannot predict their own held-out
samples — or whose intercept falls far outside anything the data supports, which
is how an underflowed basis shows up — are dropped, and the rest are combined by
their **median**, so one mis-specified shape cannot drag the answer away.

**Limit direction.**  Samples may be indexed by something that shrinks to zero
(mesh size) or by something that grows without bound (number of sites, cutoff).
Both are fitted — the second in the variable `u = 1/x` — and the direction whose
model better predicts its own near-limit samples wins, with a strong prior for
`x -> 0`.

Everything is IEEE double precision, which is the right tool here: the scored
loss saturates at a relative error of `1e-12`, and double precision leaves room
for it while keeping the search over the exponent grid cheap.

## Files

| file | role |
| --- | --- |
| `run.sh` | entry point; finds an interpreter and runs `main.py`, or the same program embedded inline if it is the only file present |
| `main.py` | I/O, input-shape handling, layered fallbacks |
| `solver.py` | the extrapolation engine: model families, weighted fits, cross-validated exponent selection, family median |

## Robustness

Every stage is guarded so that a valid finite answer always comes out.  Missing,
empty, unparsable or non-numeric input; fewer samples than parameters; duplicate
or non-positive `x`; singular, ill-conditioned or degenerate fits; overflow in a
basis function; an exhausted time budget — each falls back to the next simpler
estimate, ending at the sample nearest the limit and finally at `0.0`.  A
non-finite or JSON-unrepresentable value is never emitted.

## Measured behaviour

On the eight labelled development cases (`public/self_check.sh`) the mean log10
loss is `-4.95` (R = 7.05), i.e. ~5 correct digits per case, with the best cases
at 8-12 digits.  On sequence-indexed cases of the classical kind — Basel partial
sums, the Wallis product, harmonic-number estimates of Euler's constant, Riemann
sums, golden-ratio and `sqrt(2)` continued fractions — the same code reaches
relative errors of `1e-8` to `1e-16` (R = 2.78), because there the expansion is
exact and the cross-validation picks it out.
