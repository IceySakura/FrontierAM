# Strong Human Reference (`r1/strong` — `LAMG_cal2std_w115_t10`) for `galerkin-amg-v1`

50-point anchor selected strictly on the 36 public instances (`samples` 12 + `public` 24) per
`references/r1/SELECTION.md` and `results/BASELINE_POLICY.md` (`W_36 = 0.6556`, 0 failures,
`max_solve_s = 0.37 s` under single-threaded BLAS):

- Relaxed algebraic test vectors (`K = 4`, 3 SSOR sweeps; Brandt–Brannick–Kahl–Livshits, *SISC* 2011; Livne–Brandt, *SISC* 2012);
- Cosine-squared test-vector affinity aggregation with SOC veto (`tau_soc = 0.10`, `max_agg = 4`; Livne–Brandt 2012; Livne `LAMG+` 2026);
- Regime-aware caliber-2 contrast-safe $\ell_1$-Jacobi harmonic prolongator smoothing (`omega_P = 0.75`, caliber-1 on level 0 in lean budget, caliber-2 otherwise, with operator-complexity safeguard);
- Reverse Cuthill–McKee (RCM) ordered SSOR smoother (`omega = 1.15`; Cuthill–McKee 1969);
- Work-capped $\gamma$-cycle and smoother sweep upgrade (Notay, *SISC* 2010/2012).

Completely self-contained pure Python + NumPy + SciPy implementation (`./run.sh input.npz output.npz`).
