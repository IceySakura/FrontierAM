#!/bin/sh
exec python3 "$(dirname "$0")/estimate.py" "$1" "$2"
