#!/bin/sh
# FAMEXP2 entry point.  All paths are relative to the submission directory.
exec python3 "$(dirname "$0")/solve.py"
