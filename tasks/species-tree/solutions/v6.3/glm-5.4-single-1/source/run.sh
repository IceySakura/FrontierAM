#!/bin/sh
# Run species-tree inference: ./run.sh INPUT OUTPUT
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$DIR/species" "$1" "$2"
