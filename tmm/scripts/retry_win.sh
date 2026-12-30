#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMM_BS=16 TMM_MAXC=7; cd "$(dirname "$0")/.."
until grep -q "^DONE" results/logs/InternVL3-8B-hf__win.log; do sleep 3; done
for i in 1 2 3 4 5 6; do python scripts/04_run.py Qwen3-VL-8B-Instruct wd year:common win > results/logs/Qwen3-VL-8B-Instruct__win.log 2>&1 && break; sleep 30; done; echo WIN DONE
