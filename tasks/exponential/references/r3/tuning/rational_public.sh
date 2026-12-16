#!/bin/sh
# Run from the repository root. Public data and source are read-only, and
# the executable exists only on the temporary container's in-memory disk.
set -eu
export PYTHONPATH=. FRONTIERAM_RUNTIME="$PWD/.runtime-recal" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py \
    --kind dev --pin --memory-gib 3 --timeout "${RATIONAL_WAIT:-7200}" \
    --label 'rational public tuning' -- sh -ec '
    r3="$PWD/tasks/exponential/references/r3"
    tools="$PWD/.runtime-exp3-public/public"
    image=sha256:10654e8d187d1bd02ca703e42a81b6bd9e62f63e5d73588845326588ca5c13a8
    if [ "${1:-}" = report ]; then
        exec .venv-ops/bin/python "$r3/tuning/rational_report.py" "$2"
    fi
    if [ -n "${RATIONAL_REPORT:-}" ]; then
        .venv-ops/bin/python "$r3/tuning/rational_report.py" "$RATIONAL_REPORT"
    fi
    exec docker run --rm --pull=never --network none --cpus 1 --cpuset-cpus "$LEASE_CPUSET" \
        --cgroup-parent "$LEASE_CGROUP" --memory 3g --memory-swap 3g --pids-limit 32 \
        --read-only --tmpfs /tmp:rw,exec,size=256m \
        -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -e NUMEXPR_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$PWD/.runtime-exp3-public/data:/public:ro" \
        -v "$tools/tools/run_local.py:/task/tools/run_local.py:ro" \
        -v "$tools/sdk:/task/sdk:ro" \
        -v "$r3/rational:/src:ro" \
        -v "$r3/tuning/rational_public.py:/screen.py:ro" \
        --entrypoint /bin/sh "$image" \
        -ec "sh /src/build.sh /tmp/rational && exec python3 /screen.py \"\$@\"" -- "$@"
    ' -- "$@"
