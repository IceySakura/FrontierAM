#!/bin/sh
# FAMEXP2 solver: builds (if needed) and runs the C implementation.
# Build is input-independent and normally done by build.sh; a cached binary
# is shipped with the submission so no compilation is charged to the session.
set -e
cd "$(dirname "$0")"
if [ ! -x ./solve ]; then
    cc -O2 -march=x86-64 -mtune=generic -o solve solve.c -lm
fi
exec ./solve
