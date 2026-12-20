#!/bin/bash
# Post-processing after all revision GPU runs (InternVL interventions, D6c, visual extraction, new models).
cd "$(dirname "$0")/.."
mkdir -p logs results
L=logs
echo "post start $(date -u)"
T=InternVL3-8B-hf
for r in D1 D2 D3 D5 D6 D6c; do python scripts/99_intervene_eval.py $T $r > $L/post_eval_$r.log 2>&1; done
python scripts/99_intervene_eval.py $T D7 rev_wd144 > $L/post_eval_D7.log 2>&1
python scripts/99b_random_dist.py $T > $L/post_randdist.log 2>&1
python scripts/96_rq6_rev.py $T > $L/rq6rev_internvl2.log 2>&1
for t in Qwen3-VL-8B-Instruct $T; do python scripts/97_rq6_wd_rev.py $t > $L/post_97_$t.log 2>&1; python scripts/72_memorization.py $t > $L/post_72_$t.log 2>&1; done
python scripts/94_hard_subsets.py > $L/post_94.log 2>&1
python scripts/66_visual_probe.py $T > $L/visual_probe_internvl.log 2>&1
python scripts/21_summary.py > $L/post_21.log 2>&1
echo "POST DONE $(date -u)"
