#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs results
for m in Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-8B-hf; do
  t=${m##*/}; [ -f results/scores/$t.npz ] && continue
  echo "=== $m $(date -u)"; python scripts/40_style_scores.py --model $m --imgs 6 2>&1 | grep -v -i warning
done
echo "RQ6 SCORES DONE $(date -u)"
