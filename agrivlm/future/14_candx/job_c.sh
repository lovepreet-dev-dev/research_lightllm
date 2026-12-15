# Plan 14, Addendum C (README; fixed before these runs). workq, idempotent: a rerun skips finished outputs.
#   STAGE=seeds     C1: folds 0-4, InternVL3-1B, training seeds 1-2 of sft / candx / candx0  -> outputs/f14/fold<k>
#                   (first runs the C2 smoke test once; a smoke failure does not stop C1)
#   STAGE=backbone  C2: Qwen2.5-VL-3B, LoRA (merged before inference), seed 0                 -> outputs/f14_q3b
#                   BB=i2b: InternVL3-2B, full fine-tuning with the 1B recipe (optional run of C2) -> outputs/f14_i2b
#   STAGE=smoke_bb  tiny C2 pipeline check (train 2 steps, merge, infer 6 rows) -> outputs/f14_q3b/.smoke_ok
#   STAGE=probe     D: zero-shot visual-candidate probe (probe_visual.py; a tiny run first)  -> outputs/f14_probe
#   STAGE=judge     C3: phi-4 judge of the endpoint files                                    -> outputs/f14_judge
# Contexts, items and folds are shared with the pre-registered run (cache/f14, outputs/f14/folds.json).
# One model on disk at a time; its weights are deleted after its inference (predictions kept).
source scripts/exp/lib.sh
export MALLOC_ARENA_MAX=2   # 2026-12-13: the first seeds and Qwen runs were killed near the 32 GB RAM cap; fewer malloc
                            # arenas lower host memory and do not change the computation
STAGE=${STAGE:?set STAGE=seeds, backbone, smoke_bb or judge}
C=cache/f14; X=$C/ctx
VQA5="--sources vqa --epochs 5 --exclude-val"           # plan-08 recipe; validation images = calibration pool
QWEN=Qwen/Qwen2.5-VL-3B-Instruct
QWEN_TRAIN="--lora --lr 1e-4 --batch-size 4 --grad-accum 4 --num-workers ${NW:-6}"   # teacher's LoRA recipe (r 64), effective batch 16
space() { # space [MB]: wait (up to 6 h) until the shared disk has that much free (default 500 MB)
  local i need=$(( ${1:-500} * 1024 ))
  for i in $(seq 36); do
    [ "$(df -Pk . | awk 'NR==2{print $4}')" -ge $need ] && return 0
    echo "only $(df -Ph . | awk 'NR==2{print $4}') free on the shared disk; waiting 10 min ($(date))"; sleep 600
  done
}
missing() { for f in "$@"; do [ -s "$f" ] || return 0; done; return 1; }   # true if any file is missing/empty
# task specs for infer_items.py (globals: S setting, M model, D output dir, T task list) -- as in job.sh
t_vqa()   { if [ $1 = none ]; then T+=("vqa:$D/${M}_vqa_none.jsonl"); else T+=("vqa:$D/${M}_vqa_$1_$2.jsonl:$X/vqa_${S}_$1_$2.jsonl"); fi; }
t_items() { if [ $1 = none ]; then T+=("items:$D/${M}_items_none.jsonl"); else T+=("items:$D/${M}_items_$1_$2.jsonl:$X/items_${S}_$1_$2.jsonl"); fi; }
run() { # run <train.py args...>: train model M of setting S (globals BASE, TRAIN, LORA, K) if an output in T is
        # missing, infer, delete the weights
  local ck=$K/$S/$M need=() t
  for t in "${T[@]}"; do need+=("$(echo "$t" | cut -d: -f2)"); done
  if ! missing "${need[@]}"; then echo "skip $S/$M (done)"; return 0; fi
  echo "=== $S/$M: $* ($(date))"
  mkdir -p $D
  if [ "$LORA" = 1 ]; then
    if [ ! -f $ck/model.ok ]; then
      if [ ! -f $ck/done.json ] || [ ! -d $ck/adapter ]; then
        space 1000; python scripts/train.py --model $BASE --out $ck $TRAIN $VQA5 "$@"
      fi
      space 9000; rm -rf $ck/model                     # merged bf16 checkpoint: ~7.5 GB
      python future/14_candx/merge_lora.py --base $BASE --adapter $ck/adapter --out $ck/model
      touch $ck/model.ok
    fi
  elif [ ! -f $ck/model/model.safetensors ]; then
    space 2500                                         # room for the saved model (1.9 GB)
    python scripts/train.py --model $BASE --out $ck $TRAIN $VQA5 "$@"
  fi
  space
  python future/14_candx/infer_items.py --model $ck/model --items $C/items_$S.jsonl $(printf -- '--task %s ' "${T[@]}")
  rm -rf $ck/model $ck/adapter $ck/model.ok
}

case $STAGE in
smoke_bb)
  O=outputs/f14_q3b; SM=ckpt/f14_q3b/smoke; P=$SM/pred
  rm -rf $SM; mkdir -p $P $O
  python scripts/train.py --model $QWEN --out $SM/m $QWEN_TRAIN $VQA5 --limit 32 --max-steps 2 --batch-size 2 \
    --grad-accum 1 --exclude-categories $C/heldout_fold0.json --rag-train $X/train_fold0.jsonl --cct 0.5 --cct-mode candx
  python future/14_candx/merge_lora.py --base $QWEN --adapter $SM/m/adapter --out $SM/m/model
  python future/14_candx/infer_items.py --model $SM/m/model --items $C/items_fold0.jsonl --limit 6 \
    --task vqa:$P/vqa_none.jsonl \
    --task vqa:$P/vqa_full_candx.jsonl:$X/vqa_fold0_full_candx.jsonl \
    --task items:$P/items_full_candx.jsonl:$X/items_fold0_full_candx.jsonl \
    --task items:$P/items_full_raw.jsonl:$X/items_fold0_full_raw.jsonl
  rm -rf $SM/m/model
  for f in $P/*.jsonl; do echo "$f: $(head -c 300 $f)"; done
  touch $O/.smoke_ok
  echo "C2 smoke OK $(date)"
  ;;
seeds)
  [ -f outputs/f14_q3b/.smoke_ok ] || STAGE=smoke_bb bash future/14_candx/job_c.sh || echo "WARNING: C2 smoke failed; C1 continues"
  O=outputs/f14; K=ckpt/f14; BASE=$STUDENT; TRAIN=$STUDENT_TRAIN; LORA=0
  for s in 1 2; do                                     # seed 1 complete before seed 2
    for k in 0 1 2 3 4; do
      S=fold$k; D=$O/$S; H="--exclude-categories $C/heldout_fold$k.json"
      M=sft_s$s; T=()
      t_vqa none; t_vqa seen raw; t_vqa full raw; for m in seen photo1 full; do t_vqa $m candx; done
      t_items none; for m in seen photo1 full; do t_items $m raw; t_items $m candx; done
      run --seed $s $H
      M=candx_s$s; T=()
      t_vqa none; for m in seen photo1 full; do t_vqa $m candx; done
      t_items none; for m in seen photo1 full; do t_items $m candx; done
      run --seed $s $H --rag-train $X/train_$S.jsonl --cct 0.5 --cct-mode candx
      M=candx0_s$s; T=()
      t_vqa seen candx; t_vqa full candx; for m in seen photo1 full; do t_items $m candx; done
      run --seed $s $H --rag-train $X/train_$S.jsonl
    done
  done
  echo "C1 (seeds 1-2) done $(date)"
  ;;
backbone)
  if [ "${BB:-q3b}" = i2b ]; then                     # 2.1B: micro-batch 4 x 4 (same effective batch 16) for memory
    O=outputs/f14_i2b; K=ckpt/f14_i2b; BASE=OpenGVLab/InternVL3-2B-hf; LORA=0
    TRAIN="--lr 2e-5 --batch-size 4 --grad-accum 4"
  else
    [ -f outputs/f14_q3b/.smoke_ok ] || STAGE=smoke_bb bash future/14_candx/job_c.sh
    O=outputs/f14_q3b; K=ckpt/f14_q3b; BASE=$QWEN; TRAIN=$QWEN_TRAIN; LORA=1
  fi
  mkdir -p $O; cp outputs/f14/folds.json $O/
  for k in 0 1 2 3 4; do                               # primary-endpoint models first
    S=fold$k; D=$O/$S; H="--exclude-categories $C/heldout_fold$k.json"
    M=sft_s0; T=()
    t_vqa none; t_vqa full raw; t_items none; t_items full raw; t_items full candx
    run --seed 0 $H
    M=candx_s0; T=()
    t_vqa full candx; t_items none; t_items full candx; t_items photo1 candx
    run --seed 0 $H --rag-train $X/train_$S.jsonl --cct 0.5 --cct-mode candx
  done
  S=full; D=$O/full                                     # retrained reference and in-distribution comparison
  M=sft_s0; T=(); t_vqa none; t_vqa all raw; t_items none; t_items all raw
  run --seed 0
  M=candx_s0; T=(); t_vqa all candx; t_items all candx
  run --seed 0 --rag-train $X/train_full.jsonl --cct 0.5 --cct-mode candx
  for k in 0 1 2 3 4; do                               # renaming ablation last
    S=fold$k; D=$O/$S; H="--exclude-categories $C/heldout_fold$k.json"
    M=candx0_s0; T=(); t_vqa full candx; t_items full candx; t_items photo1 candx
    run --seed 0 $H --rag-train $X/train_$S.jsonl
  done
  echo "C2 ($BASE) done $(date)"
  ;;
probe)
  python future/14_candx/probe_visual.py --limit 8 --models ivl1b,qwen3b --out outputs/f14_probe/smoke
  python future/14_candx/probe_visual.py
  echo "D probe done $(date)"
  ;;
judge)
  python future/14_candx/judge_c.py
  echo "C3 judge done $(date)"
  ;;
seqft) # Addendum E: fine-tune on the new categories only, starting from the fold's SFT model (seed 0)
  E=outputs/f14e; KE=ckpt/f14e; mkdir -p $E cache/f14e
  [ -s cache/f14e/onlynew_fold4.json ] || python future/14_candx/seqft_sets.py
  for k in 0 1 2 3 4; do
    S=fold$k; D=$E/$S; mkdir -p $D
    if ! missing $D/base_s0_vqa_none.jsonl $D/base_s0_items_none.jsonl $D/seq_s0_vqa_none.jsonl \
                 $D/seq_s0_items_none.jsonl; then echo "skip E $S (done)"; continue; fi
    echo "=== E $S ($(date))"
    if [ ! -f $KE/$S/seq/model/model.safetensors ]; then
      if [ ! -f $KE/$S/base/model/model.safetensors ]; then
        space 3000
        python scripts/train.py --model $STUDENT --out $KE/$S/base $STUDENT_TRAIN $VQA5 --seed 0 \
          --exclude-categories $C/heldout_fold$k.json
      fi
      if missing $D/base_s0_vqa_none.jsonl $D/base_s0_items_none.jsonl; then
        python future/14_candx/infer_items.py --model $KE/$S/base/model --items $C/items_$S.jsonl \
          --task vqa:$D/base_s0_vqa_none.jsonl --task items:$D/base_s0_items_none.jsonl
      fi
      space 3000
      python scripts/train.py --model $STUDENT --init $KE/$S/base/model --out $KE/$S/seq $STUDENT_TRAIN $VQA5 \
        --seed 0 --exclude-categories cache/f14e/onlynew_fold$k.json
      rm -rf $KE/$S/base/model
    fi
    python future/14_candx/infer_items.py --model $KE/$S/seq/model --items $C/items_$S.jsonl \
      --task vqa:$D/seq_s0_vqa_none.jsonl --task items:$D/seq_s0_items_none.jsonl
    rm -rf $KE/$S/seq/model
  done
  echo "E seqft done $(date)"
  ;;
*) echo "unknown STAGE=$STAGE"; exit 2 ;;
esac
