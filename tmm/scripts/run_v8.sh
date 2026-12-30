#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd "$(dirname "$0")/.."; L=results/logs
step () { local n=$1; shift; local i; for i in 1 2 3; do echo "=== START $n $(date -u +%T)"; "$@" > $L/$n.log 2>&1 && { echo "=== OK $n $(date -u +%T)"; return 0; }; echo "!!! attempt $i failed: $n"; sleep 5; done; echo "!!! FAILED $n"; }
step Qwen3-VL-8B-Instruct__win2 python scripts/04_run.py Qwen3-VL-8B-Instruct wd year:common,style:common win2
step InternVL3-8B-hf__win2 python scripts/04_run.py InternVL3-8B-hf wd year:common,style:common win2
for m in Qwen/Qwen3-VL-2B-Instruct OpenGVLab/InternVL3-2B-hf Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-32B-Instruct; do t=${m#*/}
  step ${t}__dl python -c "from huggingface_hub import snapshot_download; snapshot_download('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'])"
  step ${t}__win3 python scripts/04_run.py $t wd year:common,style:common win3
done
echo "V8 DONE $(date -u +%T)"
