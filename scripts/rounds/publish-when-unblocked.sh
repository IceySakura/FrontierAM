#!/usr/bin/env bash
# publish-now.sh skips while any page source is uncommitted, so the dashboard has not been redeployed since another
# session started editing dashboard/dual_design.md (12-14 16:12). The board switch of 12-14 (the three repaired
# versions replacing the old ones) and the MiniMax M4 column are committed and in README.md and the task pages, but
# the served dashboard still predates them. This waits for that block to clear — without touching the other session's
# files — and then publishes once. Gives up after 12 hours.
# Log: var/stores/store/reruns/publish-when-unblocked.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/publish-when-unblocked.log
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }
say '"event": "waiting"'
for _ in $(seq 1 720); do
    dirty=$(git diff --name-only HEAD -- README.md dashboard tasks/README.md tasks/*/README.md tasks/*/meta.json | tr '\n' ' ')
    if [ -z "$dirty" ]; then
        say '"event": "unblocked"'
        scripts/rounds/publish-now.sh "dashboard catch-up: board switch and MiniMax M4"
        say "\"event\": \"published\", \"dashboard_utc\": \"$(stat -c %y /srv/frontieram-dashboard/index.html 2>/dev/null)\""
        exit 0
    fi
    sleep 60
done
say '"event": "gave_up", "still_dirty": true'
