#!/bin/sh
# Execute the FAMEXP2 solver. Rebuilds first (input-independent, pre-READY, so
# untimed) when the binary is missing or not runnable on this host.
DIR="$(dirname "$0")"
BIN="$DIR/fameexp2"
if [ -x "$BIN" ] && "$BIN" --check >/dev/null 2>&1; then
    exec "$BIN"
fi
sh "$DIR/build.sh" >&2 || exit 1
exec "$BIN"
