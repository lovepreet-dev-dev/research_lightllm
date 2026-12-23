# Experiment F (transfer paper) on AgMMU (workq): the original student and the paper-1 fine-tuned students.
# The fine-tuned weights are ckpt/e4/sft_s<seed>/model. A missing seed is reported and skipped; RETRAIN_SFT=1 trains it
# again with the paper-1 recipe (VQA and instruction data, 2 epochs), which takes several hours per seed.
source ../conference_paper/experiments/jobs/lib.sh
O=outputs/conf_f$SUFFIX; mkdir -p $O
LIMIT=""; [ "$SMOKE" = 1 ] && LIMIT="--limit 8"
python $E/readout.py --model "$STUDENT" --out $O/base.jsonl $LIMIT
for s in $SEED_LIST; do
  out=$O/sft_s$s.jsonl
  [ -s $out ] && { echo "skip $out (done)"; continue; }
  model=ckpt/e4/sft_s$s/model; own=0
  if [ ! -f $model/model.safetensors ]; then
    if [ "${RETRAIN_SFT:-0}" != 1 ]; then echo "MISSING $model: seed $s skipped (see RETRAIN_SFT)"; continue; fi
    model=ckpt/conf_f/sft_s$s/model; own=1; space 3000
    [ -f $model/model.safetensors ] || python scripts/train.py --model "$STUDENT" --out ckpt/conf_f/sft_s$s $STUDENT_TRAIN --epochs 2 --seed $s
  fi
  python $E/readout.py --model $model --out $out $LIMIT
  [ $own = 1 ] && [ "$SMOKE" != 1 ] && rm -rf $model          # only weights trained by this script
done
echo "readout finished ($(date))"
