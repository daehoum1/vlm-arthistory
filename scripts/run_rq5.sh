#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs results
set -o pipefail
python scripts/60_steer.py --model Qwen/Qwen3-VL-8B-Instruct --layers 8,16,24,32 --n-random 2 2>&1 | grep -v -i warn || echo "FAILED qwen"
python scripts/60_steer.py --model OpenGVLab/InternVL3-8B-hf --layers 7,14,21,26 --n-random 2 --batch 10 2>&1 | grep -v -i warn || echo "FAILED internvl"
echo "RQ5 DONE $(date -u)"
