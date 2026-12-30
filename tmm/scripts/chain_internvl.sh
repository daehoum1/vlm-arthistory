#!/bin/bash
# InternVL chain: matrix on WikiArt (core queue) -> exploratory runs -> year extension -> style-axis runs -> states -> smaller/larger models
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd "$(dirname "$0")/.."; t=InternVL3-8B-hf; L=results/logs
step () { local n=$1; shift; local i; for i in 1 2 3; do echo "=== START $n $(date -u +%T)"; "$@" > $L/$n.log 2>&1 && { echo "=== OK $n $(date -u +%T)"; return 0; }; echo "!!! attempt $i failed: $n"; sleep 5; done; echo "!!! FAILED $n"; return 1; }
until grep -Eq "(OK|FAILED) wa_main" $L/queue_$t.log; do sleep 2; done
for p in $(ps -eo pid,args | awk '/queue_core.sh InternVL3-8B/ && !/awk/ {print $1}'); do kill $p; done
for p in $(ps -eo pid,args | awk '/04_run.py InternVL3-8B/ && !/awk/ {print $1}'); do kill $p; done; sleep 3
scripts/queue_extra.sh $t
step ${t}__xq_wd python scripts/04_run.py $t wd style:common,year:common xq
step ${t}__wd_ext python scripts/04_run.py $t wd year:all,style:mapped yearonly
step ${t}__xq_wa python scripts/04_run.py $t wa style,year xq
step ${t}__poststates python scripts/06_poststates.py $t
scripts/queue_secondary.sh InternVL3-2B-hf InternVL3-14B-hf
echo "CHAIN DONE $(date -u +%T)"
