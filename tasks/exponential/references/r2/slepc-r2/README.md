# `slepc-r2` — Retuned SLEPc MFN Panel Member

Retuned parameter configuration of `panel/slepc` (unmodified SLEPc 3.26.1 `MFNEXPOKIT` + `FNEXP` on PETSc 3.26.1 with MPIUNI, and unmodified `stream_slepc` binary).

## Citations
- V. Hernandez, J. E. Roman, and V. Vidal, "SLEPc: A Scalable and Flexible Toolkit for the Solution of Eigenvalue Problems," *ACM Trans. Math. Softw.* **31**(3):351–362, 2005.
- SLEPc Users Manual, Matrix Function (`MFN`) chapter (v3.26).

## Licences
- PETSc 3.26.1: 2-clause BSD (`LICENSE.PETSC`).
- SLEPc 3.26.1: 2-clause BSD (`LICENSE.SLEPC`).

## Changed Parameters (vs `panel/slepc`)
- **Tolerance multiplier (`run.sh` default argument)**: loosened from `0.001` to **`10`** (`MFNSetTolerances(mfn, 10 * rtol, PETSC_DETERMINE)`).
  - Qualifies with 0 accuracy failures and `max_scaled_error = 3.786e-2 <= 0.1` across all 66 non-geometric-k16 public cases (including all 8 controls and `syn_diffusion3d_*_k16`), monotonically down to `0.001`.
  - Recovers `syn_geometric_p10_k1` from wall timeout (passes in 14.02 s) and speeds up stiff cases by 20–29% (`geomean = 0.896x` interleaved vs `panel/slepc`).
  - Note: Because `stream_slepc` calls `SlepcInitializeNoArguments()` and does not call `MFNSetFromOptions(mfn)`, and PETSc/SLEPc C headers are not bundled in the image, `ncv` (60/80) and `MFNEXPOKIT` remain unchanged.

See `SELECTION.md` and `CALIBRATION.md` for full details.
