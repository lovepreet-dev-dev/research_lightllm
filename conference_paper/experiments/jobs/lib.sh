# Shared part of the GPU drivers (sourced from ~/agrivlm by the PBS wrappers). Runs are idempotent: finished outputs are
# skipped, so a killed job is simply submitted again. One model is on disk at a time; its weights are deleted after its
# predictions are saved, as in the earlier plans. Nothing outside cache/conf*, ckpt/conf* and outputs/conf* is written.
source scripts/exp/lib.sh                                    # set -euo pipefail, STUDENT, STUDENT_TRAIN
export MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1          # fewer malloc arenas: earlier jobs hit the 32 GB RAM cap
E=../conference_paper/experiments
SMOKE=${SMOKE:-0}
TRAIN="$STUDENT_TRAIN --num-workers ${NW:-2}"
INFER=""
SUFFIX=""
SEED_LIST=${SEED_LIST:-0+1+2}; SEED_LIST=${SEED_LIST//+/ }
FOLD_LIST=${FOLD_LIST:-0+1+2+3+4}; FOLD_LIST=${FOLD_LIST//+/ }
if [ "$SMOKE" = 1 ]; then                                     # two training steps and six cases per model
  TRAIN="--lr 2e-5 --batch-size 2 --grad-accum 1 --num-workers 2 --limit 32 --max-steps 2"
  INFER="--limit 6"; SUFFIX=_smoke; SEED_LIST=0; FOLD_LIST=0
fi

space() { # space [MB]: wait (up to 6 h) until the shared disk has that much free
  local i need=$(( ${1:-500} * 1024 ))
  for i in $(seq 36); do
    [ "$(df -Pk . | awk 'NR==2{print $4}')" -ge "$need" ] && return 0
    echo "only $(df -Ph . | awk 'NR==2{print $4}') free on the shared disk; waiting 10 min ($(date))"; sleep 600
  done
  echo "no disk space after 6 h"; return 1
}

missing() { local f; for f in "$@"; do [ -s "$f" ] || return 0; done; return 1; }   # true if any file is missing or empty

# Task specs of future/14_candx/infer_items.py. Globals: S setting (fold<k>), M model name, D output folder, X contexts, T list
t_vqa()   { if [ "$1" = none ]; then T+=("vqa:$D/${M}_vqa_none.jsonl"); else T+=("vqa:$D/${M}_vqa_$1_$2.jsonl:$X/vqa_${S}_$1_$2.jsonl"); fi; }
t_items() { if [ "$1" = none ]; then T+=("items:$D/${M}_items_none.jsonl"); else T+=("items:$D/${M}_items_$1_$2.jsonl:$X/items_${S}_$1_$2.jsonl"); fi; }

pending() { # true if an output of the task list T is missing
  local t need=()
  for t in "${T[@]}"; do need+=("$(echo "$t" | cut -d: -f2)"); done
  missing "${need[@]}"
}

train() { # train <train_ext.py arguments>: model M of setting S in $K, unless its finished weights are there
  local ck=$K/$S/$M
  if [ -f "$ck/model/model.safetensors" ] && [ -f "$ck/done.json" ]; then return 0; fi
  space 3000
  python $E/train_ext.py --model "$STUDENT" --out "$ck" $TRAIN --sources vqa --epochs 5 "$@"
}

infer() { # all tasks of T with the weights of model M
  local t args=()
  for t in "${T[@]}"; do args+=(--task "$t"); done
  space
  python future/14_candx/infer_items.py --model "$K/$S/$M/model" --items "$C/items_$S.jsonl" $INFER "${args[@]}"
}

drop() { rm -rf "$K/$S/$M/model" "$K/$S/$M/done.json"; }      # weights of one finished model (made by this script)

run() { # run <train_ext.py arguments>: train, predict, delete the weights; skipped when every output exists
  if ! pending; then echo "skip $S/$M (done)"; return 0; fi
  echo "=== $S/$M ($(date))"
  mkdir -p "$D"
  train "$@"
  infer
  drop
}
