# `expokit-r2` — Retuned Expokit Panel Member

Retuned parameter and build configuration of `panel/expokit` around unmodified upstream Expokit (`vendor_expokit/expokit.f`, R. B. Sidje, *ACM TOMS* 24(1):130–156, 1998: `DSPHIV` symmetric Lanczos + `DGPADM` degree-6 irreducible Padé).

## Citations
- R. B. Sidje, "Expokit: A Software Package for Computing Matrix Exponentials," *ACM Trans. Math. Softw.* **24**(1):130–156, 1998 (Section 4: Krylov subspace dimension `m` and tolerance `tol` for `DSPHIV`).
- Expokit `vendor_expokit/README` (linking system BLAS/LAPACK in place of the minimal `blas.f`/`lapack.f` substitutes).

## Licences
- Expokit (`vendor_expokit/copyright`): academic/research distribution notice (unchanged from `panel/expokit`).
- System OpenBLAS (`libopenblas.so`) & LAPACK (`liblapack.so`): 3-clause BSD licence.

## Changed Parameters & Build Options (vs `panel/expokit`)
1. **System BLAS/LAPACK build option**: links system `-llapack -lopenblas` with `-O3 -march=x86-64-v3 -ffp-contract=fast -Wl,-z,now` (generic fallback `-O2 -march=x86-64`) and performs an input-independent 2×2 `dgpadm_` warmup before `READY\n`.
2. **Stiffness- and precision-dependent Krylov dimension `m(eta, rtol)`** ($\eta = t \|L\|_\infty$, replacing fixed `m = 30`):
   - $\eta \le 1$: `8` (`p4`), `10` (`p7`, `p10`)
   - $1 < \eta \le 20$: `14` (`p4`), `18` (`p7`), `24` (`p10`)
   - $20 < \eta \le 1500$: `24` (`p4`), `30` (`p7`), `60` (`p10`)
   - $\eta > 1500$: `60` (`p4`), `80` (`p7`, `p10`)
3. **Per-precision tolerance multiplier** (replacing `0.0003`): `p4: 0.03`, `p7: 0.01`, `p10: 0.01`.

71/72 public cases valid (43/43 manifest cases valid), 0 accuracy failures, max scaled error `9.279e-3 <= 0.1`, geomean `0.665x` interleaved vs `panel/expokit`. See `SELECTION.md` and `CALIBRATION.md`.
