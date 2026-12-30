#!/bin/bash
# exploratory runs (v4, v5) for one primary model.  usage: queue_extra.sh <tag> <log file and pattern to wait for>
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd "$(dirname "$0")/.."; t=$1; L=results/logs; A=:common; TS=year:common,style:common,ab1907:common,ba1907:common,ab1773:common,ba1773:common,copy:common
step () { local n=$1; shift; local i; for i in 1 2 3; do echo "=== START $n $(date -u +%T)"; "$@" > $L/$n.log 2>&1 && { echo "=== OK $n $(date -u +%T)"; return 0; }; echo "!!! attempt $i failed: $n"; sleep 5; done; echo "!!! FAILED $n"; return 1; }
[ -n "$2" ] && until grep -q "$3" "$2"; do sleep 3; done
step ${t}__mat python scripts/04_run.py $t wd $TS mat
step ${t}__mx  python scripts/04_run.py $t wd $TS mx
[ -f results/agg/refill__$t.csv ] || step ${t}__refill python scripts/13_refill.py $t
echo "EXTRA DONE $t $(date -u +%T)"
