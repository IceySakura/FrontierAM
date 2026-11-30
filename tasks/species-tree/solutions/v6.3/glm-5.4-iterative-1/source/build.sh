#!/bin/sh
set -e
cd "$(dirname "$0")"
g++ -O2 -o infer infer.cpp
