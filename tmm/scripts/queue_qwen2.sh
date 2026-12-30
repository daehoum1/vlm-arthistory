#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd "$(dirname "$0")/.."
until grep -q "^DONE" results/logs/Qwen3-VL-8B-Instruct__mx.log; do sleep 3; done
exec scripts/queue_secondary.sh Qwen3-VL-4B-Instruct
