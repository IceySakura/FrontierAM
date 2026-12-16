# Fluorescence v3 operator notes

The sampler is `data/private/generation/generate_final.py`; see
[the pre-draw plan](data/private/generation/PLAN.md). The adjacent `generate.py`
remains the pilot source. The final batch, its random root and labels live
only under `var/raw/experiment-variants/fluorescence-deconvolution-v3-final/`.
Keep this directory to reproduce the batch; a fresh root gives a different
benchmark. Only `statement.md` (as `problem.md`) and the 32 unlabeled pairs
with their manifest go into `.runtime-ops/fluorescence-deconvolution-v3/public.tar`.

## Setup and checks

Run from the repository root with the v1 operator runtime and image present.

```sh
export PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
dev_py() {
  nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind dev --pin \
    --memory-gib 2 --label 'deconv v3 final' -- .venv-ops/bin/python "$@"
}
```

If the frozen strong source is missing, run
`dev_py tasks/fluorescence-deconvolution/references/v3-r4-fast/assemble.py`.
Keep the local weights out of Git. The grader runs the source's executable
`build.sh` once with GCC in the evaluation image; do not ship a precompiled
`direct.so`.

For the first draw only, use `dev_py scripts/seal/prepare_fluorescence_v3.py --generate`.
Omit `--generate` to seal existing data; `--force` repacks without redrawing.
For the tests and an optional samples-only timing check:

```sh
dev_py -m unittest arena.tests.test_fluorescence_v3
nice -n 19 .venv-ops/bin/python tasks/fluorescence-deconvolution/versions/v3/grader/smoke_samples.py
```

The smoke test requests one grade slot itself (up to ten minutes), runs both
references on the 32 examples and saves `sample-smoke.json` beside the pools.
When grade slots are busy, `dev_py tasks/fluorescence-deconvolution/versions/v3/grader/smoke_samples.py --dev`
instead times fresh interpreter processes on the pinned host CPU, with
the operator Python and no container. That diagnostic writes a separate
`sample-smoke-dev.json`. Neither result calibrates the task. Target maximum
for the strong reference: 1 s, within the common hard case limit of 1.25 s.

## Calibration after registration

Run these separately; both acquire their own grading slot. Feedback uses
`FRONTIERAM_FLUOR_V3_DATA=feedback` (96 cases, `scope=public`). The scored
run must have the variable unset (192 cases, `scope=private`).

```sh
FRONTIERAM_FLUOR_V3_DATA=feedback ./bench public-baseline-v63 --task fluorescence-deconvolution-v3
env -u FRONTIERAM_FLUOR_V3_DATA ./bench --store var/stores/store-v63 baseline --task fluorescence-deconvolution-v3 --workers 1
```

For each split require the locally measured RL20 and MoDL-USRNet-3D errors
`U > W > 0`. `records.json` stores capped `nmse` and `nmse_uncapped`;
the mean of the capped values is `E`. See [the statement](statement.md)
for the score mapping and failure rules.
