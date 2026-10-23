# Stage 1 (workq): train each config on train-minus-val (seed 0), predict on validation. Idempotent.
source scripts/exp/lib.sh
source future/01_stronger_student/configs.sh
mkdir -p outputs/f01_val
if [ ! -f outputs/f01_val/.smoke_ok ]; then   # peak-memory check: heaviest config on long instruction turns
  python scripts/train.py --model $STUDENT --out ckpt/f01/smoke --sources instruct --limit 96 --max-steps 6 \
    --batch-size 4 --grad-accum 1 ${CFG[tiles8_vis]} 2>&1 | grep -E "trainable|vision|mem_gib" | tail -4
  rm -rf ckpt/f01/smoke; touch outputs/f01_val/.smoke_ok
fi
TRAIN="--lr 2e-5 --epochs 2 --batch-size 4 --grad-accum 4 --seed 0 --exclude-val"
for name in base tiles8 vis tiles8_vis; do
  out=outputs/f01_val/$name.jsonl; ck=ckpt/f01/val_$name
  [ -s $out ] && { echo "skip $name"; continue; }
  echo "=== grid $name: ${CFG[$name]} ($(date))"
  [ -f $ck/done.json ] || python scripts/train.py --model $STUDENT --out $ck $TRAIN ${CFG[$name]}
  python scripts/infer_vqa.py --model $ck/model --split val --max-patches $(patches_of $name) \
    --out $out.tmp --batch-size 16 && mv $out.tmp $out
  rm -rf $ck/model
done
python future/01_stronger_student/select_config.py
