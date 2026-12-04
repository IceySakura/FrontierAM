#!/bin/sh
set -eu
cd "$(dirname "$0")"
cc -O3 -march=x86-64-v3 -fPIC -shared infer.c winograd.c -o infer.so
