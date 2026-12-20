#!/bin/bash
# R2.11 follow-up: internal analyses for Qwen3-VL-2B and -32B (layers fixed by relative depth to the 8B choice).
cd "$(dirname "$0")/.."
mkdir -p logs results
LOG=logs
step () { local n=$1; shift; echo "=== START $n $(date -u)"; "$@" > $LOG/$n.log 2>&1
  if grep -q "Traceback" $LOG/$n.log; then echo "!!! FAILED $n"; else echo "=== OK $n $(date -u)"; fi; }
for spec in "Qwen/Qwen3-VL-2B-Instruct 6,12,19,25 20 16" "Qwen/Qwen3-VL-32B-Instruct 14,28,43,57 8 4"; do
  set -- $spec; m=$1; layers=$2; B=$3; HB=$4; t=${m##*/}; S=specs/$t
  step ${t}_download python -c "from huggingface_hub import snapshot_download; snapshot_download('$m')"
  [ -f results/hidden/$t.npz ] || step ${t}_hidden python scripts/30_extract_hidden.py --model $m --batch $HB
  step ${t}_probe python scripts/31_probe.py $t
  step ${t}_dirs python scripts/62_directions.py $t $layers
  for r in D1 D6 D6c D3 D4; do
    img=data/rev_steer280.csv; [ $r = D6 ] || [ $r = D6c ] && img=data/rev_remove.csv; [ $r = D4 ] && img=data/rev_steer140.csv
    step ${t}_$r python scripts/63_intervene.py --model $m --run $r --specs ${S}__$r.json --images $img --batch $B
  done
done
echo "SCALE DONE $(date -u)"
