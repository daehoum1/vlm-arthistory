#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMM_BS=16 TMM_MAXC=8; cd "$(dirname "$0")/.."; TS=year:common,style:common,ab1907:common,ba1907:common,ab1773:common,ba1773:common,copy:common
for t in Qwen3-VL-8B-Instruct InternVL3-8B-hf; do [ $t = InternVL3-8B-hf ] && export TMM_BS=8; for i in 1 2 3 4 5 6; do python scripts/04_run.py $t wd $TS matw > results/logs/${t}__matw.log 2>&1 && break; sleep 30; done; echo "MATW DONE $t"; done
