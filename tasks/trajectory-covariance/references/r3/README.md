# trajectory-covariance v2 — r3 reference

The active pair is `obm/` and `poisson/`. See [the official calibration](RESULTS.md)
and the [paired OBM validation](OBM_VALIDATION.md). Both implementations use the
same single-trajectory interface. Reproduce the initial selection separately:

`poisson/` is the standalone program. `SELECTION.md` specifies the fixed
grid and parent-blocked validation. `tune.py` evaluates the grid, writes
`poisson/parameters.json`, then checks the public references and the frozen
entry point in new processes. It never imports a prior implementation into
the estimator. `obm_check.py` is a separate diagnostic, not part of the
submission. No formal anchors are modified.

From the repository root, run once in a non-priority single slot:

```sh
PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py \
  --kind grade --pin --memory-gib 2 --timeout 7200 --label 'trajectory v2 r3 tune' \
  -- .venv-ops/bin/python tasks/trajectory-covariance/references/r3/tune.py
```

The timestamped directory under `var/raw/traj-v2-r3/` contains `grid.json`
and `grid.npz` (arm order and per-case contributions), `selection.json`
(parent groups, folds, OOF and refit errors), a JSON file per cold pass
(error, time, peak RSS and SHA-256 per output), the predictions, and
`summary.json`. Indices use the public manifest's order. Each child inherits
the lease affinity and 2 GiB address-space limit. An alarm bounds its wall
time; the measured duration also includes process creation and exit. The
three candidate passes compare byte hashes, not just scalar errors.

For r1 OBM the primary comparison uses the original `run.sh` and R package
when available. Without that dependency the diagnostic follows the public
[CRAN mcmcse 1.5-0 release](https://cran.r-project.org/package=mcmcse):
50,000-row marginal ACF tail cap, thresholded AR pilot, `d`-capped order,
cube-root OBM bandwidth, and `mobmC`'s actual `b/n` normalization for `b>1`.
This is labeled `obm_check`, never a timed execution of R. Reported scores
below the strong reference's raw loss depend only on that measured strong
reference, not on the weak anchor.
