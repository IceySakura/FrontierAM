# v3 r5 — public selection protocol, 2026-12-16

Written before loading v3 arrays or measuring a candidate. This is an independent
CPU development experiment, **not** a calibration. Use only the `samples` (32)
then `feedback` (96) subsets of
`var/raw/experiment-variants/fluorescence-deconvolution-v3-final`. Use truths
only in the external public metric. Do not train, fit weights to labels, read
strata, classify cases, or use IDs, seeds, other cases, other data or cached
answers at inference. Select one fixed algorithm and one set of global
hyperparameters. Never tune on feedback.

## Sources and candidate family

* Start with the human `r4/source/modl_usr_2s_m.npz`, the unchanged r4
  two-stage MoDL-USRNet-3D prior and the single-threaded `v3-r4-fast` packed
  SIMD kernels. The latter's assembled source is a read-only control. All
  builds use independent copies. No retraining. Sources: Aggarwal, Mani &
  Jacob (TMI 2019, MoDL), Zhang et al. (CVPR 2020, USRNet), Weigert et al.
  (Nat. Methods 2018, CARE), Perez et al. (AAAI 2018, FiLM), Lim et al.
  (CVPRW 2017, geometric self-ensemble), Georganas et al. (SC 2018, CPU
  convolutions); prior and inference provenance in `../r4/source/README.md`
  and `../v3-r4-fast/SELECTION.md`.
* Use the actual PSF convolution `A` on the zero-extended volume, center crop,
  its exact transpose, and sensitivity `S=Aᵀ1`. Recompute all noise quantities
  from this case. Compare r4's de-censored Haar fit to physical projection
  `a=1/P∈[1/200,1/12]`, `s≥max(0.003,0.6a)` and an alternative local
  high-pass variance fit. In the latter, use unit-energy separable differences,
  group by local intensity, and estimate `var ≈ a μ + s²` correcting for
  clipping (Foi et al., TIP 2008). For `Y=max(X,0)`, `b=E[(-X)₊]`,
  `q=E[(-X)₊²]`, the moments satisfy
  `E[Y]=μ+b`, `var(Y)=aμ+s²-q-2μb-b²`. The censoring corrections may use
  Gaussian or Poisson/Gaussian approximations (Tobin 1958; Dempster, Laird &
  Rubin 1977). Compare partial mixing with the original estimator, including
  keeping the old conditioning for a network trained with that estimator.
* Test scale and regularization changes to the r4 forward pass: `scale=c RMS(y)`
  with matching units for the noise and output; step counts / multipliers on
  the five-shift CG Wiener bank, on the weighted CG regularization or on its
  residual, and relaxation `x=[z₁+t(z₂-z₁)]₊` of its two prior stages.
  Keep the joint `(volume, PSF, descriptors)` transforms consistent. Use
  geometric self-averaging over fixed axis flips and/or lateral transpose.
  Sources: Jegerlehner (1996), Frommer (2003), Dong, Roth & Schiele (NeurIPS
  2020), Lim et al. above. No per-family policy.
* Additional **post**-prior forward consistency: with `μ=Ax`, variance
  `v=a μ+s²`, use `r=y-μ` or replace the zeros by conditional censored
  residuals. Try unweighted and inverse-variance `W`, and flat or
  intensity-weighted positive diagonal mobility `D`. Solve a few steps of
  `(D^½ Aᵀ W A D^½ + λ I) u = D^½ Aᵀ W r` then use `δ=D^½ u`, or a single
  sensitivity-normalized backprojection / damped multiplicative step.
  This is a small proximal data correction, not another learned layer.
  Sources: Landweber (1951); Richardson (JOSA 1972), Lucy (AJ 1974);
  Bonettini et al. (Inverse Problems 2009, scaled gradient projection);
  Aggarwal et al. above.
* Test small global intensity and boundary corrections, including
  `[g(1+h(1-S))(x + ηδ + d(x-Bx))]₊` with `B` a unit-mass local binomial
  smoothing filter with constant-preserving extension. May separate axial
  and lateral detail or use a mild power law in RMS units. This tests
  residual bias from the fixed learned prior without changing the PSF.
  Classical high-boost filtering: Gonzalez & Woods, Digital Image Processing.
  Use projection onto nonnegative intensities; no input-dependent lookup.

## Order, elimination and freeze

1. **Screen the expensive part** using only samples. Pair all options on
   the same cases; allow one-view in-process screening and reuse of common
   intermediates. Include unchanged r4. Short coordinate sweeps, not a
   Cartesian product: original / projected / alternative noise or blends,
   `c` in `[0.65,1.5]`, noise multipliers `[0.5,2]`, bank steps `6–12`,
   regularization multipliers `[0.5,2]`, stage relaxation `[0.5,1.5]`.
   Promote only improvements in mean capped nMSE across **all 32**, prefer
   the simpler original within 0.0001. Check promising combinations and
   recheck at multiple views. Limit to 50 expensive single-view equivalents
   per sample before final timing, shortening sweeps for the CPU budget.
2. **Test engineering combinations** on samples. Compare 2, 3 or 4 views
   including axial flip and balanced lateral flips/transpose. Tune cheap
   post-prior consistency on the same 32: zero step as control, then 1–6
   steps, `λ` between 0.005 and 2 in normalized weight units, damping from
   0 to 1. Test boundary strength `[-0.5,0.5]`, gain and power in
   `[0.8,1.2]`, detail strength `[-0.4,0.6]`. Use short grids and optional
   local refinements. Keep and report ablations. Reject nonfinite, negative,
   invalid or over-budget builds. Reject extra postprocessing if its total
   improvement is <0.0001. Check robustness by paired win counts and
   leave-one-out mean differences; prefer the simpler option for fragile
   gains. No split-specific or individual-case constants.
3. **Cold samples and freeze**: check timing of the best practical variant(s)
   from process creation through normal exit, one new `python -I -B
   solution.py INPUT OUTPUT` per case. Target max ≤1.00 s, hard limit 1.25 s.
   If the best accuracy option is too slow, drop views or expensive
   correction in sample-tested order. Save a fixed configuration and package
   digest before feedback. No feedback if no viable package. Keep the
   existing control untouched even if the candidate wins.
4. **One independent feedback pass**: on all 96 run only the frozen r5, the
   unchanged r4-fast and RL20. Same controls on the 32 cold samples.
   RL20 is a local independent implementation of the stated weak method:
   positive constant start, 20 updates `x ← x Aᵀ(y / max(Ax,ε)) / max(S,ε)`.
   It is a public comparison, not an assertion of identity with an uninspected
   grading package. Rotate execution order; do not delete slow cases or
   resample. Validate exactly one float32/64 array of shape 32³, nonnegative
   and finite. Report mean, p95, max, violations, paired differences and
   raw errors. Recommend a replacement only if the candidate beats r4-fast
   on both splits, is valid on all 128, and no cold case exceeds 1.00 s.
   If not, report that outcome without changing the frozen algorithm.

Run computations and compilation under one pinned non-priority broker dev
lease at a time, nice 19, 2 GiB, one numerical thread. Aim ≤15 core-min,
ceiling ~20; no container/private scoring, calibration, publishing or git.
Use `var/raw/fluor-v3-r5/` for all working files and logs.

Metric (float64, all voxels): `e=min(1,mean((pred-clean)²)/max(mean(clean²),1e-12))`,
`E=mean(e)`. Within each split rerun `U=RL20`, `W=r4-fast` locally.
For `U>W>0`, map `E≥U` to 0, `W≤E<U` to `50(U-E)/(U-W)`, and `E<W` to
`100-50E/W`; r4-fast is 50/100. A submission failure, including any
timeout, scores 0; infrastructure failure is unmeasured. No historical anchor.
