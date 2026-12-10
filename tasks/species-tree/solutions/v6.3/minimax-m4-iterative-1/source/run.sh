#!/bin/sh
# usage: ./run.sh INPUT.genes.tre OUTPUT.pred.tre
set -e
dir=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$dir/st" ]; then
  g++ -O2 -std=c++17 -o "$dir/st" "$dir/st.cpp" || g++ -O2 -o "$dir/st" "$dir/st.cpp"
fi
exec "$dir/st" "$1" "$2" -m "13,0.005,0.9,4,1;12,0,0,4,0.5;1,0,0,4,0.45;2,0,0,4,0.5"
