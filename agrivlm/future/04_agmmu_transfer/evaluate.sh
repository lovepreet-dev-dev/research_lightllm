# workq: all models on AgMMU (idempotent), then the analysis. Smoke-tests two models on 8 questions first.
set -euo pipefail
O=outputs/f04; mkdir -p $O
T=Qwen/Qwen2.5-VL-7B-Instruct
declare -A M=(
  [zs_internvl3_1b]="--model OpenGVLab/InternVL3-1B-hf"
  [sft_s0]="--model ckpt/e4/sft_s0/model"
  [ours_s0]="--model ckpt/e4c/gkd_rkl_cb_s0/model"
  [vis_s0]="--model ckpt/f01/test_vis_s0/model"
  [zs_qwen7b]="--model $T"
  [teacher]="--model $T --adapter ckpt/e2/teacher/adapter"
)
if [ ! -f $O/.smoke_ok ]; then
  python scripts/eval_agmmu.py ${M[ours_s0]} --limit 8 --out $O/smoke_student.jsonl
  python scripts/eval_agmmu.py ${M[teacher]} --limit 8 --batch-size 2 --out $O/smoke_teacher.jsonl
  rm -f $O/smoke_*; touch $O/.smoke_ok
fi
for k in zs_internvl3_1b sft_s0 ours_s0 vis_s0 zs_qwen7b teacher; do
  [ -s $O/$k.jsonl ] && { echo "skip $k"; continue; }
  bs=4; [[ $k == zs_qwen7b || $k == teacher ]] && bs=2     # 7B fits a 24 GB slice at batch 2
  python scripts/eval_agmmu.py ${M[$k]} --batch-size $bs --out $O/$k.jsonl
done
python future/04_agmmu_transfer/analysis.py
