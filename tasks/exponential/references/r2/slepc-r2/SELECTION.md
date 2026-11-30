# Parameter Selection Protocol — `slepc-r2`

Written prior to any tuning run of `slepc-r2`.

## Unchanged algorithm
Upstream SLEPc 3.26.1 (`MFNEXPOKIT` + `FNEXP`) and PETSc 3.26.1 shared libraries and `stream_slepc` binary are completely unmodified.

## Documented knob to tune
- **Tolerance multiplier (`argv[1]` of `run.sh` / `stream_slepc`)**, setting `MFNSetTolerances(mfn, multiplier * rtol, PETSC_DETERMINE)`:
  - Frozen baseline: `0.001`.
  - Candidate grid: `{10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001}`.

## Public data used
- Screening across representative public cases (all precisions and stiffnesses), followed by full verification across all 72 truth-qualified public cases in `data/` (43 manifest cases + 29 additional public cases + all 8 control cases).

## Qualification and selection objective
- **Qualification (strict, 10x margin):** Zero accuracy failures on all 72 public cases, all 8 control cases pass, and maximum scaled error across completed requests is $\le 0.1$ (monotonically down to `0.001`).
- **Selection objective:** Among qualifying multipliers, minimize wall time measured inside the pinned task Docker container, interleaved with the frozen `panel/slepc` (`0.001`) control in the same period.
