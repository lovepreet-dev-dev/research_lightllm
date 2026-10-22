# Shared helpers for experiment drivers (sourced). Runs are idempotent: finished outputs are skipped.
set -euo pipefail
STUDENT=${STUDENT:-OpenGVLab/InternVL3-1B-hf}
TEACHER=${TEACHER:-Qwen/Qwen2.5-VL-7B-Instruct}
HELD=$HOME/data/agri_llava/heldout_categories.json
STUDENT_TRAIN="--lr 2e-5 --batch-size 8 --grad-accum 2"   # epochs: STUDENT_EPOCHS at call time (default 2)

# student_run <stage> <name> <keep:0|1> [train.py args...]
student_run() {
  local stage=$1 name=$2 keep=$3; shift 3
  local ck=ckpt/$stage/$name pred=outputs/$stage/$name.jsonl
  mkdir -p outputs/$stage
  if [ -s "$pred" ]; then echo "skip $stage/$name (done)"; return; fi
  echo "=== $stage/$name: $* ($(date))"
  [ -f $ck/done.json ] || python scripts/train.py --model "$STUDENT" --out $ck $STUDENT_TRAIN --epochs ${STUDENT_EPOCHS:-2} "$@"
  python scripts/infer_vqa.py --model $ck/model --out $pred.tmp --batch-size 32 && mv $pred.tmp $pred
  python scripts/infer_vqa.py --model $ck/model --out outputs/$stage/${name}.long.jsonl --batch-size 16 \
    --no-short-prompt --max-new-tokens 128 || true
  [ "$keep" = 1 ] || rm -rf $ck/model           # storage: keep only checkpoints needed later
}
