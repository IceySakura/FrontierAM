#!/bin/sh
# conic r2 grid after the ihvp r2 sweep and the species r2 grid have finished (fewer competing grade leases)
cd /data/workspace/FrontierAM
until [ -f var/stores/store-v63/ihvp-v4/r2-tuning/v2/selection.json ] && [ "$(wc -l < /tmp/sp-r2/results.jsonl 2>/dev/null || echo 0)" -ge 374 ]; do sleep 300; done
PYTHONPATH=$PWD nexus/.venv/bin/python scripts/analyze/conic-r2-sweep.py grid > var/stores/store/reruns/conic-r2-sweep.log 2>&1
echo grid done >> var/stores/store/reruns/conic-r2-sweep.log
