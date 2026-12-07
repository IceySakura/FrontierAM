# SFM value-query frontier — Phase 1, 2026-12-07

The [topic and comparison regime](TOPIC.md) fix the objective and resource. This is a literature freeze for review; a practical anchor is not certified merely by listing it here.

## TRIVIAL-BOUND (mandatory)

**Premise tags: \(\varnothing\)**, relative to the base problem. No integrality, known scale, graph representation, sparsity, success parameter, or prior query transcript. At \(Q=0\) return \(\varnothing\); the gap is exactly \(f(\varnothing)-f^*=-f^*\). At \(Q\ge1\) query \(f(V)\), compare to the known \(f(\varnothing)=0\), and return the better endpoint; the gap is exactly \(\min\{f(\varnothing),f(V)\}-f^*\). Use one extra query if the oracle is supplied unnormalized and neither endpoint value is known. In v4 both endpoints are known equal, so returning either costs zero queries and has gap \(-f^*\).

```text
if Q = 0: return ∅
if f(V) < 0: return V
return ∅
```

In terms of magnitude parameters (not assumed given to the algorithm), its uniform gap bound is \(\min(M,nF)\) at \(Q=0\), and \(\min(M,\lfloor n/2\rfloor F)\) at \(Q\ge1\): telescope the marginal bound along the paths between a minimizer and each endpoint. Without specifying a scale there is no finite absolute uniform gap for arbitrary real-valued functions. In v4 this endpoint has normalized gap \(1\), hence raw per-case error \(1\), **not** the empirical 0-score anchor. Compare endpoint certificates at equal specificity (instance-relative or uniform); do not compare a uniform bound numerically to a particular instance's \(-f^*\).

## Preliminary anchor evidence

- **CJK14 (Fujishige–Wolfe):** best measured v4 paper candidate in the [pre-registered head-to-head](../references/r4/SELECTION.md), not yet an eligible or practically validated Phase 1 \(R_0\). Its exact theorem is scale-dependent and its approximation theorem must be tested separately for dominance.
- **ALS20 (stochastic Lovász method):** public \(E_{60}=0.9221\) versus CJK14 \(0.4496\) and historical `Weak-RandLocal` \(0.7258\). The two-way comparison did not test a Lovász cutting-plane method.
- **Practical counterexample:** the [frontier standard](../../../results/DUAL_TASK_FRONTIER_STANDARD_20261207.md) records \(E=0.1244\) versus \(W=0.4323\), ratio \(0.29\), for the shaved-face Lovász affine-lower-model submission. On the old below-reference-error branch \(100-50E/W\), this is \(85.61/100\) using the unrounded run values. These are historical same-run numbers, not new calibration.
