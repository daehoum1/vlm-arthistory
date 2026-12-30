#!/bin/bash
# After the core queue of a primary model: style-question directions (v3), post-intervention states, then secondary models.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."; t=$1; shift; L=results/logs
step () { local n=$1; shift; local i; for i in 1 2 3; do echo "=== START $n $(date -u +%T)"; "$@" > $L/$n.log 2>&1 && { echo "=== OK $n $(date -u +%T)"; return 0; }; cp $L/$n.log $L/$n.fail$i.log; echo "!!! attempt $i failed: $n"; sleep 5; done; echo "!!! FAILED $n"; return 1; }
until grep -q "QUEUE DONE $t" $L/queue_$t.log; do sleep 5; done
[ -f results/directions/${t}__S.npz ] || step ${t}__03b python scripts/03b_directions_style.py $t
step ${t}__xq_wd python scripts/04_run.py $t wd style:common,year:common xq
step ${t}__xq_wa python scripts/04_run.py $t wa style,year xq
step ${t}__poststates python scripts/06_poststates.py $t
[ $# -gt 0 ] && scripts/queue_secondary.sh "$@"
echo "AFTER DONE $t $(date -u +%T)"
