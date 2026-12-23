# Experiments A-D on the five VQA-Bench folds (workq). Order = priority; every seed is complete before the next one.
#   STAGES=R+A+C+D+B+C0   R one archived CanDx model trained again (reproduction)   A trained with raw cases
#                         C variable library   D fine-tuning with and without replay   B names only   C0 C without renaming
#   SMOKE=1               two training steps and six cases per model, separate folders
source ../conference_paper/experiments/jobs/lib.sh
STAGES=${STAGES:-R+A+C+D+B+C0}; STAGES=${STAGES//+/ }
C=cache/conf; X=$C/ctx; K=ckpt/conf$SUFFIX; O=outputs/conf$SUFFIX
python - <<'E'
import json, sys
if not json.load(open("outputs/conf/rebuild/verify.json"))["pass"]:
    sys.exit("the rebuilt lists were not verified; see outputs/conf/rebuild/verify.json")
E
CCT="--cct 0.5 --cct-mode candx"

for stage in $STAGES; do
  for s in $SEED_LIST; do
    for k in $FOLD_LIST; do
      S=fold$k; D=$O/$S; T=()
      H="--exclude-val --seed $s"; KNOWN="--exclude-categories $C/heldout_$S.json"
      case $stage in
      R) [ "$s$k" = 00 ] || continue
         M=candx_s0; t_items full candx; t_items seen candx
         run $H $KNOWN --rag-train $X/train_$S.jsonl $CCT ;;
      A) M=raft_s$s; for m in seen photo1 full; do t_items $m raw; done; t_vqa seen raw; t_vqa full raw
         run $H $KNOWN --rag-train $X/train_${S}_raw.jsonl ;;
      B) M=names_s$s; for m in seen photo1 full; do t_items $m names; done; t_vqa seen names; t_vqa full names
         run $H $KNOWN --rag-train $X/train_${S}_names.jsonl $CCT ;;
      C) M=var_s$s; for m in seen photo1 full; do t_items $m candx; done; t_vqa seen candx; t_vqa full candx
         run $H $KNOWN --rag-train $X/train_$S.jsonl --alt-contexts $X/train_${S}_var.jsonl $CCT ;;
      C0) M=var0_s$s; for m in seen photo1 full; do t_items $m candx; done; t_vqa seen candx; t_vqa full candx
         run $H $KNOWN --rag-train $X/train_$S.jsonl --alt-contexts $X/train_${S}_var.jsonl ;;
      D) # the known-disease student, then two updates that start from its weights
         M=base_s$s; T=(); t_items none; t_vqa none; todo=0; pending && todo=1
         for M in seq_s$s replay_s$s; do T=(); t_items none; t_vqa none; pending && todo=1; done
         if [ $todo = 0 ]; then echo "skip $S/D seed $s (done)"; continue; fi
         echo "=== $S/D seed $s ($(date))"; mkdir -p "$D"
         M=base_s$s; T=(); t_items none; t_vqa none
         train $H $KNOWN
         infer
         BASE=$K/$S/$M/model
         M=seq_s$s; T=(); t_items none; t_vqa none
         run $H --init "$BASE" --only-uids $C/onlynew_$S.json
         M=replay_s$s; T=(); t_items none; t_vqa none
         run $H --init "$BASE" --only-uids $C/replay_${S}_s$s.json
         M=base_s$s; drop ;;
      *) echo "unknown stage $stage"; exit 2 ;;
      esac
    done
  done
  echo "stage $stage finished ($(date))"
done
