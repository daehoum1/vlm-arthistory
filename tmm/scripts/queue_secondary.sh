#!/bin/bash
# Secondary models at the same relative depth.  usage: queue_secondary.sh <tag> [<tag> ...]
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."; L=results/logs
step () { local n=$1; shift; local i; for i in 1 2 3; do echo "=== START $n $(date -u +%T)"; "$@" > $L/$n.log 2>&1 && { echo "=== OK $n $(date -u +%T)"; return 0; }; cp $L/$n.log $L/$n.fail$i.log; echo "!!! attempt $i failed: $n"; sleep 5; done; echo "!!! FAILED $n"; return 1; }
set -- $(echo "$@" | sed "s/InternVL3-14B-hf/Qwen3-VL-32B-Instruct InternVL3-14B-hf/")   # 32B before 14B
for t in "$@"; do
  [ -f ../results/hidden/$t.npz ] || step ${t}__states python scripts/02_states.py $t year
  step ${t}__directions python scripts/03_directions.py $t
  step ${t}__wd         python scripts/04_run.py $t wd year:common,style:common,ab1907:common,ba1907:common,ab1773:common,ba1773:common,copy:common lite
  step ${t}__wa         python scripts/04_run.py $t wa year,style lite
done
echo "SECONDARY DONE $(date -u +%T)"
