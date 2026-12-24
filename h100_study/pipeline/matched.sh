#!/usr/bin/env bash
# R is the first of the 15 fresh fixed-library fits. Never repeat it for H.
set -euo pipefail
source ../conference_paper/experiments/jobs/lib.sh
C=cache/conf; X=$C/ctx; K=ckpt/conf$SUFFIX; O=outputs/conf$SUFFIX
for s in $SEED_LIST; do
  for k in $FOLD_LIST; do
    S=fold$k; D=$O/$S
    for system in ${MATCHED:-candx raft var}; do
      T=(); M=${system}_s$s
      args=(--exclude-val --seed "$s" --exclude-categories "$C/heldout_$S.json")
      kind=candx
      case $system in
        raft) kind=raw; args+=(--rag-train "$X/train_${S}_raw.jsonl") ;;
        candx|var)
          args+=(--rag-train "$X/train_$S.jsonl" --cct 0.5 --cct-mode candx)
          if [ "$system" = var ]; then args+=(--alt-contexts "$X/train_${S}_var.jsonl"); fi ;;
        *) exit 2 ;;
      esac
      for view in seen photo1 full fixed1; do t_items "$view" "$kind"; done
      t_vqa seen "$kind"; t_vqa full "$kind"
      run "${args[@]}"
    done
  done
done
