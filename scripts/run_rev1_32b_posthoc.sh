#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs results
m=Qwen/Qwen3-VL-32B-Instruct; t=Qwen3-VL-32B-Instruct
python -c "from huggingface_hub import snapshot_download; snapshot_download('$m')" > logs/${t}_dl2.log 2>&1
python scripts/63_intervene.py --model $m --run D1b --specs specs/${t}__D1b.json --images data/rev_steer280.csv --batch 8 > logs/${t}_D1b.log 2>&1
grep -q Traceback logs/${t}_D1b.log && echo FAILED || echo OK
echo "POSTHOC DONE $(date -u)"
