#!/bin/sh
# Offline build of the single-file C solver.  Tries tuned flags first and keeps
# them only if the resulting binary actually executes on this machine.
cd "$(dirname "$0")" || exit 1
CC=${CC:-gcc}
LIBS="-lm -llapack -lblas"
FLAGS=""
for cand in "-O3 -march=native -mtune=native -funroll-loops" \
            "-O3 -march=x86-64-v3" "-O3" "-O2"; do
  if $CC $cand -o solver_try solver.c $LIBS >/dev/null 2>&1; then
    ./solver_try </dev/null >/dev/null 2>&1
    rc=$?
    rm -f solver_try
    # 0..1 are our normal protocol exits; >=128 means killed by a signal
    if [ "$rc" -lt 128 ]; then FLAGS="$cand"; break; fi
  fi
done
[ -n "$FLAGS" ] || FLAGS="-O2"
$CC $FLAGS -o solver solver.c $LIBS || exit 1
rm -f solver_try
chmod +x solver
echo "built solver with: $FLAGS" >&2
