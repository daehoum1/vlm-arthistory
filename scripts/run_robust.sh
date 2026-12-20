#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs results
for m in Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-8B-hf; do
  for v in yearB:year styleRev:style styleShuf:style styleB:style; do
    python scripts/10_infer.py --model $m --task ${v#*:} --variant ${v%:*} --batch 16 2>&1 | grep -E -i "error|Traceback" && echo "FAILED $m $v"
    echo "done $m $v $(date -u)"
  done
done
echo "ROBUST DONE $(date -u)"
