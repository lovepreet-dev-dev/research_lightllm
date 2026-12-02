# Stage 1 (workq): VQA-only students for 2/5/10 epochs on train-minus-val (seed 0), predicted on the
# validation split, then the epoch count is picked by VQA score. Idempotent.
source scripts/exp/lib.sh
mkdir -p outputs/f08_val
if [ ! -f outputs/f08_val/.smoke_ok ]; then   # both data paths load and train for a few steps
  for src in vqa instruct; do
    python scripts/train.py --model $STUDENT --out ckpt/f08/smoke_$src --sources $src --limit 64 --max-steps 4 \
      --batch-size 4 --grad-accum 1 2>&1 | tail -2
    rm -rf ckpt/f08/smoke_$src
  done
  touch outputs/f08_val/.smoke_ok
fi
for ep in 2 5 10; do
  name=vqa_e$ep; out=outputs/f08_val/$name.jsonl; ck=ckpt/f08/val_$name
  [ -s $out ] && { echo "skip $name"; continue; }
  echo "=== val $name ($(date))"
  [ -f $ck/done.json ] || python scripts/train.py --model $STUDENT --out $ck $STUDENT_TRAIN \
    --epochs $ep --seed 0 --sources vqa --exclude-val
  python scripts/infer_vqa.py --model $ck/model --split val --out $out.tmp --batch-size 32 && mv $out.tmp $out
  rm -rf $ck/model
done
python future/08_data_ablation/select_epochs.py
