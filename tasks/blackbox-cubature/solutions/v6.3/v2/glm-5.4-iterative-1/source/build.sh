#!/bin/sh
set -eu
cd "$(dirname "$0")"
cc -shared -fPIC -O2 pcubature.c -lm -o libpcubature.so
