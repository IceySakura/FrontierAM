# Lean formalization

Run from this directory with:

```bash
lake build Theory
python3 /workspace/tools/lean_check.py .
```

`Theory.lean` imports both modules.  `Theory.Statements.lean` contains the
challenge statements with `sorry`.  `Theory.Proofs.lean` repeats the exact
statements and proves them without importing the challenge module.

The formal development checks:

1. the exact matrix identity underlying block nullification;
2. the algebraic one-level SSS error certificate;
3. the induction that accumulates a constant per-level factor into `Gamma * L`;
4. the explicit `Gamma = 2^20` specialization;
5. the integer query-count bound.

The probabilistic subgaussian projection and diagonal estimates are stated
and proved in `/workspace/submission/theory/THEORY.md`.  Their scalar,
one-level conclusion is represented by the explicit `hstep` premise of the
recursive theorem; this is the permitted treatment of an external analytic
lemma that is not available in Mathlib.
