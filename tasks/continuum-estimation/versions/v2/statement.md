# Task name

Continuum estimation from positive discretization levels (v2)

# Problem description

A deterministic numerical calculation provides approximations y at positive discretization levels x. Estimate the
limiting value as x tends to zero.

The calculations are of the kinds met in numerical practice, for example composite quadrature rules (including
integrands with endpoint singularities), time-stepping schemes for ordinary differential equations, finite-difference
formulas, partial sums of convergent series and quantities with smooth asymptotic expansions. Every scored problem
converges with a smooth error trend, but the orders, the number and kind of correction terms (including logarithmic
factors) and the size of the higher-order terms are unknown and differ from case to case. The values are shifted and
scaled, and the levels rescaled, case by case. Inputs include four or five distinct positive levels, on possibly
nonuniform grids. The calculations behind the cases and their limiting values are private.

# Algorithm objective

Implement one reusable CPU program that infers the limiting value from the current x, y observations. Minimize the
error across the complete evaluation batch. This is a one-dimensional fixed-observation problem: additional
calculations and uncertainty-interval outputs are outside this task.

# Algorithm constraints

Each invocation runs offline in Linux x86-64, with one logical CPU, 2 GiB RAM, at most 128 candidate processes and a
60-second wall-clock limit including startup, imports, reading, computation, writing and exit. Use one thread. The
bundled numerical runtime is Python 3.11.15, NumPy 1.26.4 and SciPy 1.12.0; dependencies must work offline. For
development, invoke /workspace/runtime/bin/python3 explicitly; the verifier puts that interpreter first on PATH, so
run.sh may call python3. Each case starts a fresh process with a fresh copy of the source and empty result and
temporary directories. Read only the current input, public materials and submission files. No hidden files, answer
tables, test-case identification, cross-invocation state or network use is permitted.

# Delivery requirements

Submit source, README.md and run.sh in /workspace/submission. The evaluator runs `/bin/sh /workspace/submission/run.sh`
without arguments. No separate build step is provided; any initialization belongs inside the 60-second invocation.

Read /workspace/inputs/input.json, an object containing exactly x and y arrays of equal length. Values are finite JSON
numbers; x values are strictly positive and distinct. Do not assume the arrays are sorted. Write
/workspace/result/output.json containing exactly one field: `{"estimate": 0.0}` with a finite JSON number. Booleans,
numeric strings, duplicate keys, NaN, Infinity and additional fields are invalid. Create the result directory if needed
and exit successfully. For local development, run.sh may accept optional INPUT and OUTPUT paths; its no-argument
behavior must follow the paths above. Submit only ordinary files: links and special files are rejected. The source
package is limited to 64 MiB and 10,000 files; output.json must be at most 64 KiB.

# Evaluation metric

For an estimate z and private limiting value t, the per-case loss is `abs(z - t) / max(1, abs(t))`, clipped to
[1e-12, 1]. The raw metric over the 256 scored cases is

    R = 12 + mean over the cases of log10(loss)

so lower is better and R = 0 means every limit right to twelve digits; each tenfold reduction of the error on every
case lowers R by one. An invalid, missing, late or unsuccessful output on any case makes the whole submission score
zero. Evaluation infrastructure errors produce no score and are reported separately.

Two references are rerun on the evaluation machine: first-order Richardson extrapolation through the two finest
levels (R_U, 0 points) and a generalized Richardson extrapolation with unknown exponents fitted by variable projection,
tuned on public data only (R_W, 50 points), with R_U > R_W > 0. The score is 0 when R >= R_U,
50 (R_U - R) / (R_U - R_W) when R_W <= R < R_U, and 100 - 50 R / R_W when R < R_W.

# Development materials and data entry

/workspace/public/dev holds eight example inputs with their limiting values (`case_NNN.input.json`,
`case_NNN.truth.json`), drawn from the same distribution as the scored cases. Run `sh /workspace/public/self_check.sh`
to run your submission on them and see each loss and R, or `python3 /workspace/public/check.py INPUT OUTPUT TRUTH` to
check one prediction. When the protocol offers test submissions, they are scored on 128 held-out cases from the same
distribution (never shown), with the same metric and mapping and the references measured on those cases.
