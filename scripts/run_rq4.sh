#!/bin/sh
# Waits for the generation queue (run_all.sh) to finish, then extracts hidden states and runs probes.
cd "$(dirname "$0")/.."
while ! grep -q "ALL DONE" results/run_all.log; do sleep 120; done
for m in Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-8B-hf; do
  tag=$(basename $m)
  [ -f results/hidden/$tag.npz ] || python3 scripts/30_extract_hidden.py --model $m --batch 8 2>&1 | grep -v -i warn | tail -2
  python3 scripts/31_probe.py $tag > results/probe__$tag.log 2>&1 && echo "probe done $tag $(date)"
done
echo "RQ4 DONE $(date)"
