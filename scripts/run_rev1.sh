#!/bin/bash
# Revision-1 GPU queue. Every step is checked for Python tracebacks (lesson from the hidden OOM in run_rq6.sh).
cd "$(dirname "$0")/.."
mkdir -p logs results
LOG=logs
step () {  # name, command...
  local n=$1; shift
  echo "=== START $n $(date -u)"
  "$@" > $LOG/$n.log 2>&1
  if grep -q "Traceback" $LOG/$n.log; then echo "!!! FAILED $n (see $LOG/$n.log)"; else echo "=== OK $n $(date -u)"; fi
}
for m in Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-8B-hf; do
  t=${m##*/}; B=20; [ "$t" = "InternVL3-8B-hf" ] && B=10
  S=specs/$t
  step ${t}_D1 python scripts/63_intervene.py --model $m --run D1 --specs ${S}__D1.json --images data/rev_steer280.csv --batch $B
  step ${t}_D6 python scripts/63_intervene.py --model $m --run D6 --specs ${S}__D6.json --images data/rev_remove.csv --batch $B
  step ${t}_D3 python scripts/63_intervene.py --model $m --run D3 --specs ${S}__D3.json --images data/rev_steer280.csv --batch $B
  step ${t}_D4 python scripts/63_intervene.py --model $m --run D4 --specs ${S}__D4.json --images data/rev_steer140.csv --batch $B
  step ${t}_D2 python scripts/63_intervene.py --model $m --run D2 --specs ${S}__D2.json --images data/rev_steer280.csv --batch $B
  step ${t}_D5 python scripts/63_intervene.py --model $m --run D5 --specs ${S}__D5.json --images data/rev_steer280.csv --batch $B
  step ${t}_D7 python scripts/63_intervene.py --model $m --run D7 --specs ${S}__D7.json --images data/rev_wd144.csv --root ${WIKIDATA_IMAGES:-images/wikidata} --cross-source --batch $B
  step ${t}_yearcond python scripts/64_extra_infer.py --model $m --variant styleYearCond --batch 16
  step ${t}_joint python scripts/64_extra_infer.py --model $m --variant joint --batch 16
  step ${t}_outl_year python scripts/10_infer.py --model $m --task year --sample outliers --batch 16
  step ${t}_outl_style python scripts/10_infer.py --model $m --task style --sample outliers --batch 16
  step ${t}_blank python scripts/64_extra_infer.py --model $m --variant blank --sample rev_steer280 --batch 16
  step ${t}_crop80 python scripts/64_extra_infer.py --model $m --variant crop80 --batch 16
  step ${t}_title python scripts/64_extra_infer.py --model $m --variant title --batch 16
  [ "$t" = "Qwen3-VL-8B-Instruct" ] && step ${t}_hires python scripts/64_extra_infer.py --model $m --variant hires --sample rev_remove --batch 8
done
echo "REV1 GPU DONE $(date -u)"
