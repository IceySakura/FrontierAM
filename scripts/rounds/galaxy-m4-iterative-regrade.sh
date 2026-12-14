#!/usr/bin/env bash
# galaxy-gravity-v4, MiniMax M4 iterative attempt 1: the 12-10 grading failed 9 cells on cpu_timeout, but 11 of its 14
# timed-out repetitions were 1 of 3 (the same code finished inside the limit on the other two), with the worst overshoot
# 0.33%. Every other model's galaxy-v4 timeouts are 3 of 3, i.e. deterministic over-limit; that signature appears only
# here, so this script re-measured the same frozen submission to test whether the first grading was contention-affected
# (results/OPEN_ITEMS.md: infrastructure -> unmeasured and regrade, never 0), using the same 7 shards and the same
# shared isolation as every other cell so nothing about the measurement differs.
# Result (12-14, machine otherwise idle, load 0.3): the pattern reproduces — 17 timed-out cases, 12 of them 1 of 3,
# worst overshoot 0.37%, score 0.1347 against 1.4468 on 12-10. The submission simply runs at the CPU limit with no
# margin and crosses it at random, which is the model's own behaviour, not contention. The scheduled 12-10 measurement
# therefore stands as the cell's score and this run is kept as score.regrade-20261214.json.
# Log: var/stores/store/reruns/galaxy-m4-iterative-regrade.log
set -uo pipefail
cd "$(dirname "$0")/../.."
R=$PWD
STORE=var/stores/store-v63
SUB=galaxy-gravity-v4-20261210T160118Z-6818e6
OUT=tasks/galaxy-gravity/solutions/v6.3/v4/minimax-m4-iterative-1
REF=suite-galaxy-gravity-v4-20261129T100823Z-1a588f
LOG=var/stores/store/reruns/galaxy-m4-iterative-regrade.log
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

[ -f "$OUT/score.contended.json" ] || cp "$OUT/score.json" "$OUT/score.contended.json"
say "\"event\": \"regrade_started\", \"submission\": \"$SUB\""
id=$(FRONTIERAM_RUNTIME=$R/.runtime-recal ./bench --store $STORE suite --task galaxy-gravity-v4 \
     --submission "$SUB" --shards 7 --isolation shared --cap-s 3600 \
     | python3 -c "import json,sys;print(json.loads(sys.stdin.readlines()[-1])['id'])") || { say '"event": "suite_failed"'; exit 1; }
say "\"event\": \"suite\", \"id\": \"$id\""
FRONTIERAM_RUNTIME=$R/.runtime-recal ./bench --store $STORE grade-worker --task galaxy-gravity-v4 --workers 7 --drain \
    >> var/stores/store/reruns/v63-worker.log 2>&1
.venv-ops/bin/python scripts/grade/galaxy-v4-suite-score.py --store $STORE --reference "$REF" \
    --candidate "$id" --out "$OUT/score.json" --per-group >> var/stores/store/reruns/v63-score.log 2>&1
say "\"event\": \"regrade_done\", \"suite\": \"$id\", \"score\": $(python3 -c "import json;print(json.load(open('$OUT/score.json')).get('score'))")"
