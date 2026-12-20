#!/bin/bash
# R2.12: behavioural evaluation of two newer-generation models; weights deleted afterwards (user-approved policy).
cd "$(dirname "$0")/.."
mkdir -p logs results
LOG=logs
for m in Qwen/Qwen3.5-9B OpenGVLab/InternVL3_5-8B-HF; do
  t=${m##*/}; echo "=== $m $(date -u)"
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$m')" > $LOG/dl_$t.log 2>&1 || { echo "FAILED download $m"; continue; }
  B=16; [[ "$t" == InternVL* ]] && B=10
  for task in year style; do
    python scripts/10_infer.py --model $m --task $task --batch $B > $LOG/new_${t}_$task.log 2>&1
    grep -q Traceback $LOG/new_${t}_$task.log && echo "FAILED $m $task" || echo "ok $m $task $(date -u)"
  done
  python scripts/20_eval.py $t full > $LOG/new_${t}_eval.log 2>&1 && echo "eval done $t"
done
echo "NEWMODELS DONE $(date -u)"
