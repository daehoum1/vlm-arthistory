#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs results
R=${WIKIDATA_IMAGES:-images/wikidata}
for m in Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-8B-hf; do
  for t in year style; do
    python scripts/10_infer.py --model $m --task $t --sample wd_sample --root $R --batch 16 2>&1 | grep -v -i warn | tail -2 || echo "FAILED $m $t"
  done
done
echo "WD DONE $(date -u)"
