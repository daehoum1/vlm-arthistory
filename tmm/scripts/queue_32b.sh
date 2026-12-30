#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd "$(dirname "$0")/.."
until grep -q "CHAIN DONE" results/logs/chain_internvl.log && grep -q "^OK" results/logs/download_32b.log; do sleep 10; done
exec scripts/queue_secondary.sh Qwen3-VL-32B-Instruct
