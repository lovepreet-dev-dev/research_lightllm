# Paper 2, C1 (workq, idempotent): modality ablation on AgMMU-Ctx for 8 models x 8 input conditions.
# Fine-tuned students are the paper-1 seed-0 checkpoints; WiSE-FT alpha=0.5 is rebuilt from them.
set -euo pipefail
O=outputs/p2/c1; mkdir -p $O
T=Qwen/Qwen2.5-VL-7B-Instruct
declare -A M=(
  [zs_internvl3_1b]="--model OpenGVLab/InternVL3-1B-hf"
  [zs_internvl3_2b]="--model OpenGVLab/InternVL3-2B-hf"
  [sft_1b]="--model ckpt/e4/sft_s0/model"
  [ours_1b]="--model ckpt/e4c/gkd_rkl_cb_s0/model"
  [wise_1b]="--model ckpt/p2/wise_ours_s0_a0.5"
  [zs_qwen3b]="--model Qwen/Qwen2.5-VL-3B-Instruct"
  [zs_qwen7b]="--model $T"
  [teacher]="--model $T --adapter ckpt/e2/teacher/adapter"
)
ORDER="zs_internvl3_1b wise_1b teacher zs_qwen7b sft_1b ours_1b zs_qwen3b zs_internvl3_2b"
if [ ! -f $O/.smoke_ok ]; then
  python future/11_agmmu_ctx/eval_ctx.py ${M[teacher]} --limit 8 --batch-size 2 --out-dir $O/smoke
  rm -rf $O/smoke; touch $O/.smoke_ok
fi
if [ ! -f ckpt/p2/wise_ours_s0_a0.5/model.safetensors ]; then
  python future/05_wise_ft/interpolate.py --ft ckpt/e4c/gkd_rkl_cb_s0/model --alpha 0.5 --out ckpt/p2/wise_ours_s0_a0.5
fi
for k in $ORDER; do
  [ -s $O/$k/summary.json ] && { echo "skip $k"; continue; }
  bs=4; [[ $k == zs_qwen7b || $k == teacher ]] && bs=2
  echo "=== $k ($(date))"
  python future/11_agmmu_ctx/eval_ctx.py ${M[$k]} --batch-size $bs --out-dir $O/$k
done
rm -rf ckpt/p2/wise_ours_s0_a0.5
echo "C1 done $(date)"
