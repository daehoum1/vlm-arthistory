#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMM_BS=16 TMM_MAXC=7; cd "$(dirname "$0")/.."
until [ $(cat results/logs/*__matw.log | grep -c "^DONE") -ge 2 ]; do sleep 5; done
for t in Qwen3-VL-8B-Instruct InternVL3-8B-hf; do [ $t = InternVL3-8B-hf ] && export TMM_BS=8; for i in 1 2 3 4 5 6; do python scripts/04_run.py $t wa year win > results/logs/${t}__win_wa.log 2>&1 && break; sleep 30; done; echo "WINWA DONE $t"; done
