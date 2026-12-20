#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs results
R=${WIKIDATA_IMAGES:-images/wikidata}
python scripts/40_style_scores.py --model Qwen/Qwen3-VL-8B-Instruct --imgs 6 --sample wd_sample --root $R 2>&1 | grep -E "saved|Error" || echo FAILED qwen
python scripts/40b_style_scores_cached.py --model OpenGVLab/InternVL3-8B-hf --sample wd_sample --root $R 2>&1 | grep -E "saved|Error" || echo FAILED internvl
echo "WDSCORES DONE $(date -u)"
