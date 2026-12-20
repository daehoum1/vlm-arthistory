#!/bin/bash
# Second revision queue: last-token removal (D6c) + Qwen D6b follow-up; checks tracebacks.
cd "$(dirname "$0")/.."
mkdir -p logs results
LOG=logs
step () { local n=$1; shift; echo "=== START $n $(date -u)"; "$@" > $LOG/$n.log 2>&1
  if grep -q "Traceback" $LOG/$n.log; then echo "!!! FAILED $n"; else echo "=== OK $n $(date -u)"; fi; }
step Qwen3-VL-8B-Instruct_D6c python scripts/63_intervene.py --model Qwen/Qwen3-VL-8B-Instruct --run D6c --specs specs/Qwen3-VL-8B-Instruct__D6c.json --images data/rev_remove.csv --batch 20
step InternVL3-8B-hf_D6c python scripts/63_intervene.py --model OpenGVLab/InternVL3-8B-hf --run D6c --specs specs/InternVL3-8B-hf__D6c.json --images data/rev_remove.csv --batch 10
echo "REV1B DONE $(date -u)"
