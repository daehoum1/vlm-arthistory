#!/bin/bash
# Core queue for one primary model. Every step is checked for tracebacks; finished work is skipped on restart.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."; t=$1; L=results/logs
step () { local n=$1; shift; local i; for i in 1 2 3; do echo "=== START $n $(date -u +%T)"; "$@" > $L/${t}__$n.log 2>&1 && { echo "=== OK $n $(date -u +%T)"; return 0; }; cp $L/${t}__$n.log $L/${t}__$n.fail$i.log; echo "!!! attempt $i failed: $n"; sleep 5; done; echo "!!! FAILED $n"; return 1; }
F=ab1907,ba1907,ab1773,ba1773,copy; W=$(echo $F | sed 's/,/:common,/g'):common
[ -f results/states/${t}__copy.npz ] || step states python scripts/02_states.py $t
[ -f results/directions/$t.npz ] || step directions python scripts/03_directions.py $t
step wd_main    python scripts/04_run.py $t wd year:common,style:common,$W main
step wa_main    python scripts/04_run.py $t wa year,style,$F main
step wd_ext     python scripts/04_run.py $t wd year:all,style:mapped yearonly
echo "QUEUE DONE $t $(date -u +%T)"
