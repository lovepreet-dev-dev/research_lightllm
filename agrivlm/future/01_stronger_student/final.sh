# Stage 2 (workq): best validation config on the full training set, 3 seeds, test predictions. Idempotent.
source scripts/exp/lib.sh
source future/01_stronger_student/configs.sh
BEST=$(python -c "import json;print(json.load(open('outputs/f01_val/best.json'))['best'])")
echo "best config on validation: $BEST (${CFG[$BEST]})"
mkdir -p outputs/f01_test
for s in 0 1 2; do
  out=outputs/f01_test/${BEST}_s$s.jsonl; ck=ckpt/f01/test_${BEST}_s$s
  [ -s $out ] && { echo "skip $out"; continue; }
  [ -f $ck/done.json ] || python scripts/train.py --model $STUDENT --out $ck \
    --lr 2e-5 --epochs 2 --batch-size 4 --grad-accum 4 --seed $s ${CFG[$BEST]}
  python scripts/infer_vqa.py --model $ck/model --max-patches $(patches_of $BEST) --out $out.tmp --batch-size 16 && mv $out.tmp $out
  [ $s = 0 ] || rm -rf $ck/model     # keep seed 0 for plan 03 (edge latency)
done
