#!/usr/bin/env bash
# Saved e4 seed 0 is normally present. The original e4 driver discarded seeds 1 and 2.
set -euo pipefail
source ../conference_paper/experiments/jobs/lib.sh
O=outputs/conf_f$SUFFIX
mkdir -p "$O"
limit=(--batch-size 4)
if [ "$SMOKE" = 1 ]; then limit=(--limit 8); fi
python "$E/readout.py" --model "$STUDENT" --out "$O/base.jsonl" "${limit[@]}"
for s in $SEED_LIST; do
  target="$O/sft_s$s.jsonl"
  if [ -s "$target" ] && [ -s "$target.meta.json" ]; then continue; fi
  model="ckpt/e4/sft_s$s/model"
  if [ ! -s "$model/model.safetensors" ]; then
    ck="ckpt/conf_f$SUFFIX/sft_s$s"
    model="$ck/model"
    space 3000
    if [ ! -s "$model/model.safetensors" ] || [ ! -s "$ck/done.json" ]; then
      python scripts/train.py --model "$STUDENT" --out "$ck" $TRAIN --sources vqa,instruct --epochs 2 --seed "$s"
    fi
  fi
  python "$E/readout.py" --model "$model" --out "$target" "${limit[@]}"
done
