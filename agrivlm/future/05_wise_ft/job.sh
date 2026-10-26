# workq: build each interpolated student, evaluate on VQA-Bench test + AgMMU, delete it. Idempotent.
set -euo pipefail
O=outputs/f05; mkdir -p $O
declare -A FT=([sft]=ckpt/e4/sft_s0/model [ours]=ckpt/e4c/gkd_rkl_cb_s0/model)
for m in sft ours; do for a in 0.25 0.5 0.75; do
  n=${m}_a$a; ck=ckpt/f05/$n
  if [ -s $O/${n}_vqa.jsonl ] && [ -s $O/${n}_agmmu.jsonl ]; then echo "skip $n"; continue; fi
  [ -f $ck/model.safetensors ] || python future/05_wise_ft/interpolate.py --ft ${FT[$m]} --alpha $a --out $ck
  [ -s $O/${n}_vqa.jsonl ] || { python scripts/infer_vqa.py --model $ck --out $O/${n}_vqa.jsonl.tmp --batch-size 32 && mv $O/${n}_vqa.jsonl.tmp $O/${n}_vqa.jsonl; }
  [ -s $O/${n}_agmmu.jsonl ] || python scripts/eval_agmmu.py --model $ck --out $O/${n}_agmmu.jsonl
  rm -rf $ck
done; done
python future/05_wise_ft/analysis.py
