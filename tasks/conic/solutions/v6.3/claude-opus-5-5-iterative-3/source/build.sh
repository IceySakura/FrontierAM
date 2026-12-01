#!/bin/sh
# Compile the LDL library and pre-populate a bytecode cache (the stdlib ships without .pyc files).
# Never fails: a prebuilt libldl.so is shipped as fallback and the cache is optional.
cd "$(dirname "$0")" || exit 0
if gcc -O3 -fPIC -shared -o libldl.so.new ldl.c -lm 2>/dev/null; then
  mv -f libldl.so.new libldl.so
fi
rm -rf pycache.new
mkdir -p pycache.new 2>/dev/null
if PYTHONPYCACHEPREFIX="$(pwd)/pycache.new" OPENBLAS_NUM_THREADS=1 python3 warmup.py >/dev/null 2>&1; then
  rm -rf pycache && mv pycache.new pycache
else
  rm -rf pycache.new
fi
exit 0
