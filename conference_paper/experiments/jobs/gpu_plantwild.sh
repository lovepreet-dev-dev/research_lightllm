# Experiment E on PlantWild (workq): naming, five folds of the disease classes. One seed of every system comes first.
#   SMOKE=1  two training steps and six cases per model, separate folders
source ../conference_paper/experiments/jobs/lib.sh
SYSTEMS=${SYSTEMS:-candx+raft+var+sft+candx0}; SYSTEMS=${SYSTEMS//+/ }
C=cache/conf_pw; X=$C/ctx; K=ckpt/conf_pw$SUFFIX; O=outputs/conf_pw$SUFFIX
[ -s $C/context_stats.json ] || { echo "run jobs/prepare_plantwild.sh first"; exit 1; }

for s in $SEED_LIST; do
  for k in $FOLD_LIST; do
    for system in $SYSTEMS; do
      S=fold$k; D=$O/$S; M=${system}_s$s; T=()
      H="--pairs $C/turns.jsonl --exclude-categories $C/heldout_$S.json --seed $s"
      LIST="--rag-train $X/train_$S.jsonl"
      case $system in
      sft)    t_items none; for m in seen full; do t_items $m raw; t_items $m candx; done; run $H ;;
      raft)   for m in seen full; do t_items $m raw; done; run $H --rag-train $X/train_${S}_raw.jsonl ;;
      candx)  for m in seen five full; do t_items $m candx; done; run $H $LIST --cct 0.5 --cct-mode candx ;;
      candx0) for m in seen five full; do t_items $m candx; done; run $H $LIST ;;
      var)    for m in seen five full; do t_items $m candx; done
              run $H $LIST --alt-contexts $X/train_${S}_var.jsonl --cct 0.5 --cct-mode candx ;;
      *) echo "unknown system $system"; exit 2 ;;
      esac
    done
  done
  echo "seed $s finished ($(date))"
done
