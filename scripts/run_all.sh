#!/bin/sh
# Sequential zero-shot runs (year and style prompts) over the model lineup, followed by scoring.
# Usage: bash scripts/run_all.sh   (the third argument of run() is unused)
cd "$(dirname "$0")/.."
run() {  # model batch keep(1/0)
  m=$1; b=$2; keep=$3; tag=$(basename $m)
  echo "=== $m $(date)"
  python3 -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.py','*.jinja','*.tiktoken'])" || return
  for t in year style; do python3 scripts/10_infer.py --model $m --task $t --batch $b 2>&1 | grep -v -i warn | tail -1; done
  python3 scripts/20_eval.py $tag full > /dev/null && echo "eval done $tag"
}
run Qwen/Qwen3-VL-2B-Instruct 16 1
run Qwen/Qwen3-VL-4B-Instruct 16 1
run Qwen/Qwen3-VL-8B-Instruct 16 1
run Qwen/Qwen2.5-VL-3B-Instruct 16 1
run OpenGVLab/InternVL3-2B-hf 16 1
run OpenGVLab/InternVL3-8B-hf 16 1
run llava-hf/llava-1.5-7b-hf 16 1
run llava-hf/llava-onevision-qwen2-7b-ov-hf 16 1
run OpenGVLab/InternVL3-14B-hf 12 0
run Qwen/Qwen3-VL-32B-Instruct 8 0
run Qwen/Qwen2.5-VL-32B-Instruct 8 0
run OpenGVLab/InternVL3-38B-hf 6 0
echo "ALL DONE $(date)"
