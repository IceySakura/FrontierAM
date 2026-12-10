#!/bin/sh
# Conic solver entry point: ./run.sh --input IN.npz --output OUT.npz
DIR=$(cd "$(dirname "$0")" && pwd)
BIN="$DIR/bin/conicsolver"
if [ ! -x "$BIN" ]; then
    # last resort: build into the submission directory
    mkdir -p "$DIR/bin"
    cc -O2 -o "$BIN" "$DIR"/src/*.c -lm 2>/dev/null || \
    gcc -O2 -o "$BIN" "$DIR"/src/*.c -lm || exit 1
fi
exec "$BIN" "$@"
