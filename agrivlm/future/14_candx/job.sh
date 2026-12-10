# Plan 14 (CanDx), workq, idempotent: a resume job skips finished outputs. Protocol: README.md (pre-registered).
#  0) smoke test of every new step (smoke.sh; skipped once outputs/f14/.smoke_ok exists)
#  1) folds, names, items and every context file (candidates.py)
#  2) folds 0-4, primary-endpoint models first: SFT and CanDx (rho 0.5), seed 0
#  3) folds 0-4: CanDx without renaming (rho 0)
#  4) full setting (all categories): seed 0 of SFT / CanDx / CanDx rho 0, then seeds 1-2 of SFT and CanDx
#  5) optional: RAFT on raw cases (full setting)
# One model (1.9 GB) on disk at a time; its weights are deleted after its inference (predictions kept). Every write
# first waits for room on the shared disk (space).
source scripts/exp/lib.sh
P=f14; O=outputs/$P; C=cache/$P; K=ckpt/$P; X=$C/ctx
VQA5="--sources vqa --epochs 5 --exclude-val"            # plan-08 recipe; validation images = calibration pool
mkdir -p $O $C $K
space() { # space [MB]: wait (up to 6 h) until the shared disk has that much free (default 500 MB)
  local i need=$(( ${1:-500} * 1024 ))
  for i in $(seq 36); do
    [ "$(df -Pk . | awk 'NR==2{print $4}')" -ge $need ] && return 0
    echo "only $(df -Ph . | awk 'NR==2{print $4}') free on the shared disk; waiting 10 min ($(date))"; sleep 600
  done
}
missing() { for f in "$@"; do [ -s "$f" ] || return 0; done; return 1; }   # true if any file is missing/empty
# task specs for infer_items.py (globals: S setting, M model, D output dir, T task list)
t_vqa()   { if [ $1 = none ]; then T+=("vqa:$D/${M}_vqa_none.jsonl"); else T+=("vqa:$D/${M}_vqa_$1_$2.jsonl:$X/vqa_${S}_$1_$2.jsonl"); fi; }
t_items() { if [ $1 = none ]; then T+=("items:$D/${M}_items_none.jsonl"); else T+=("items:$D/${M}_items_$1_$2.jsonl:$X/items_${S}_$1_$2.jsonl"); fi; }
t_cand()  { T+=("cand:$D/${M}_cand_$1.jsonl:$X/items_${S}_$1_candx.jsonl:$D/${M}_items_$1_candx.jsonl"); }
t_samp()  { if [ $1 = none ]; then T+=("samples:$D/${M}_samples_none.jsonl"); else T+=("samples:$D/${M}_samples_$1.jsonl:$X/items_${S}_$1_candx.jsonl"); fi; }
run() { # run <train.py args...>: train model M of setting S if any output in T is missing, infer, delete the weights
  local ck=$K/$S/$M need=() t
  for t in "${T[@]}"; do need+=("$(echo "$t" | cut -d: -f2)"); done
  if ! missing "${need[@]}"; then echo "skip $S/$M (done)"; return 0; fi
  echo "=== $S/$M: $* ($(date))"
  mkdir -p $D
  if [ ! -f $ck/model/model.safetensors ]; then
    space 2500                                   # room for the saved model (1.9 GB)
    python scripts/train.py --model $STUDENT --out $ck $STUDENT_TRAIN $VQA5 "$@"
  fi
  space
  python future/14_candx/infer_items.py --model $ck/model --items $C/items_$S.jsonl $(printf -- '--task %s ' "${T[@]}")
  rm -rf $ck/model
}
# ---- 0) smoke ----
[ -f $O/.smoke_ok ] || bash future/14_candx/smoke.sh
# ---- 1) candidates and contexts ----
[ -s $O/candidate_stats.json ] && [ -s $X/train_fold4.jsonl ] && [ -s $X/train_full_raw.jsonl ] || \
  python future/14_candx/candidates.py --settings full,fold0,fold1,fold2,fold3,fold4
FOLDS="0 1 2 3 4"
# ---- 2) folds: SFT and CanDx (primary endpoint) ----
for k in $FOLDS; do
  S=fold$k; D=$O/$S; H="--exclude-categories $C/heldout_fold$k.json"
  M=sft_s0; T=()
  t_vqa none; t_vqa seen raw; t_vqa full raw; for m in seen photo1 full; do t_vqa $m candx; done
  t_items none; for m in seen photo1 full; do t_items $m raw; t_items $m candx; done
  t_cand seen; t_cand full; t_samp none
  run --seed 0 $H
  M=candx_s0; T=()
  t_vqa none; for m in seen photo1 full; do t_vqa $m candx; done
  t_items none; for m in seen photo1 full; do t_items $m candx; done
  for m in seen photo1 full; do t_cand $m; done; t_samp full
  run --seed 0 $H --rag-train $X/train_$S.jsonl --cct 0.5 --cct-mode candx
done
# ---- 3) folds: CanDx without renaming (rho 0) ----
for k in $FOLDS; do
  S=fold$k; D=$O/$S; H="--exclude-categories $C/heldout_fold$k.json"
  M=candx0_s0; T=()
  t_vqa seen candx; t_vqa full candx; for m in seen photo1 full; do t_items $m candx; done; t_cand full
  run --seed 0 $H --rag-train $X/train_$S.jsonl
done
# ---- 4) full setting (memory all) ----
S=full; D=$O/full
full_models() { # full_models <seed>
  local s=$1
  M=sft_s$s; T=()
  t_vqa none; t_vqa all raw; t_vqa all candx; t_items none; t_items all raw; t_items all candx; t_cand all
  [ $s = 0 ] && t_samp none
  run --seed $s
  M=candx_s$s; T=()
  t_vqa all candx; t_vqa none; t_items all candx; t_items none; t_cand all
  [ $s = 0 ] && t_samp all
  run --seed $s --rag-train $X/train_full.jsonl --cct 0.5 --cct-mode candx
  if [ $s = 0 ]; then
    M=candx0_s0; T=(); t_vqa all candx; t_items all candx; t_cand all
    run --seed 0 --rag-train $X/train_full.jsonl
  fi
}
for s in 0 1 2; do full_models $s; done
# ---- 5) optional: RAFT on raw cases (plan-13 format, no renaming) ----
M=raft_s0; T=(); t_vqa all raw; t_items all raw
run --seed 0 --rag-train $X/train_full_raw.jsonl
echo "plan 14 GPU part done $(date)"
