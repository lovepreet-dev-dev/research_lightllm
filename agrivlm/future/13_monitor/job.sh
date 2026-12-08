# Plan 13 (workq, idempotent: a resume job skips finished outputs). See README.md for the protocol.
#  1) image embeddings (CLIP + the student's own vision tower) and case-memory retrieval files per split
#  2) per held-out split s in 0 1 2 and seed in 0 1 2: SFT, RAFT and RAFT+CCT students trained on the seen categories only
#     (VQA-Bench train, 5 epochs = plan-08 recipe), tested without memory and with the seen / full / seen+n memories
#  3) seed 0 of each split: language-side features (hidden states, sampled answers) and WiSE-FT for the baselines
#  4) in-distribution reference: RAFT on all categories (3 seeds), full memory
# Models are deleted after use; predictions are kept.
# Model weights (1.9 GB each) are transient, and the shared /Data1 disk is often full (48095 died writing one), so they
# live on the node's RAM disk inside this job's 32 GB memory request (node: 1 TB RAM; peak about 27 GB while a model is
# saved after training). They are removed when the job ends; the small training logs are copied to ckpt/f13.
source scripts/exp/lib.sh
P=f13; O=outputs/$P; C=cache/$P; L=ckpt/$P; K=/dev/shm/$(id -un)_$P
mkdir -p $K && chmod 700 $K
trap 'rm -rf "$K"' EXIT
trap 'exit 143' TERM INT HUP
VIEW=${VIEW:-$(python -c "import json;print(json.load(open('outputs/f13/view.json'))['chosen']['view'])")}   # select_view.py
echo "case-memory view: $VIEW"
EMB=$C/emb_vqa.npz
VQA5="--sources vqa --epochs 5"
RAFT_MEMS="seen_nd seen+1_nd seen+2_nd full_nd seen full"   # _nd = near-duplicates of the query removed (main)
mkdir -p $O $C $L
space() { # wait (up to 6 h) until the shared disk has >= 500 MB free; predictions and features are small
  local i
  for i in $(seq 36); do
    [ "$(df -Pk . | awk 'NR==2{print $4}')" -ge 512000 ] && return 0
    echo "only $(df -Ph . | awk 'NR==2{print $4}') free on the shared disk; waiting 10 min ($(date))"; sleep 600
  done
}
inf() { # inf <out> <rag file or ""> <model dir>
  local out=$1 rag=$2 m=$3
  [ -s $out ] || { space; python scripts/infer_vqa.py --model $m ${rag:+--rag $rag} --batch-size 32 --out $out.tmp && mv $out.tmp $out; }
}
train() { # train <ckpt> <args...>   (models are deleted after use, so retrain whenever the weights are missing)
  local ck=$1; shift
  [ -f $ck/model/model.safetensors ] && return 0
  space
  python scripts/train.py --model $STUDENT --out $ck $STUDENT_TRAIN "$@"
  mkdir -p $L/${ck#$K/} && cp $ck/args.json $ck/done.json $ck/train_log.jsonl $L/${ck#$K/}/
}
missing() { for f in "$@"; do [ -s "$f" ] || return 0; done; return 1; }   # true if any file is missing/empty
# ---- 0) smoke test of every new step (tiny) ----
if [ ! -f $O/.smoke_ok ]; then
  S=$K/smoke; rm -rf $S; mkdir -p $S
  [ -s $EMB ] || python future/13_monitor/explore.py --stage embed --emb $EMB
  python future/13_monitor/memory_retrieve.py --emb $EMB --view $VIEW --split 2 --out-dir $S/rag
  python scripts/train.py --model $STUDENT --out $S/raft $VQA5 --limit 64 --max-steps 2 --batch-size 4 --grad-accum 1 \
    --exclude-categories $HOME/data/agri_llava/heldout_categories_split2.json --rag-train $S/rag/train_split2.jsonl --cct 0.5
  python scripts/infer_vqa.py --model $S/raft/model --rag $S/rag/test_seen_nd_split2.jsonl --limit 4 --out $S/p.jsonl
  python future/13_monitor/features.py --model $S/raft/model --split 2 --out $S/f --hidden --samples 2 --limit 4
  rm -rf $S; touch $O/.smoke_ok
fi
# ---- 1) embeddings + retrieval files ----
[ -s $EMB ] || python future/13_monitor/explore.py --stage embed --emb $EMB
for s in 0 1 2 none; do
  tag=$([ $s = none ] && echo full || echo split$s)
  [ -s $O/rag/stats_$tag.json ] || python future/13_monitor/memory_retrieve.py --emb $EMB --view $VIEW --split $s --out-dir $O/rag
done
# ---- 2) + 3) held-out splits ----
for seed in 0 1 2; do          # seed-major: every split gets seed 0 before any split gets seed 1
  for s in 0 1 2; do
    D=$O/split$s; mkdir -p $D
    X="--exclude-categories $HOME/data/agri_llava/heldout_categories_split$s.json"
    # SFT on seen categories (no memory at training time)
    ck=$K/split$s/sft_s$seed
    need=($D/sft_s$seed.jsonl $D/sft_s${seed}_seen_nd.jsonl $D/sft_s${seed}_full_nd.jsonl)
    [ $seed = 0 ] && need+=($D/sft_s0_samples.jsonl $D/wise_s0.jsonl)
    if missing "${need[@]}"; then
      train $ck $VQA5 --seed $seed $X
      inf $D/sft_s$seed.jsonl "" $ck/model
      for m in seen_nd full_nd; do inf $D/sft_s${seed}_$m.jsonl $O/rag/test_${m}_split$s.jsonl $ck/model; done
      if [ $seed = 0 ]; then
        [ -s $D/sft_s0_samples.jsonl ] || python future/13_monitor/features.py --model $ck/model --split $s --out $D/sft_s0 --hidden --samples 5
        [ -f $K/split$s/wise_s0/model.safetensors ] || [ -s $D/wise_s0.jsonl ] || \
          python future/05_wise_ft/interpolate.py --ft $ck/model --alpha 0.5 --out $K/split$s/wise_s0
        inf $D/wise_s0.jsonl "" $K/split$s/wise_s0; rm -rf $K/split$s/wise_s0
      fi
      rm -rf $ck/model
    fi
    # RAFT on seen categories: every training turn gets its retrieved cases (memory = seen, own image excluded)
    ck=$K/split$s/raft_s$seed
    need=($D/raft_s${seed}_none.jsonl); for m in $RAFT_MEMS; do need+=($D/raft_s${seed}_$m.jsonl); done
    [ $seed = 0 ] && need+=($D/raft_s0_samples.jsonl)
    if missing "${need[@]}"; then
      train $ck $VQA5 --seed $seed $X --rag-train $O/rag/train_split$s.jsonl
      inf $D/raft_s${seed}_none.jsonl "" $ck/model
      for m in $RAFT_MEMS; do inf $D/raft_s${seed}_$m.jsonl $O/rag/test_${m}_split$s.jsonl $ck/model; done
      [ $seed = 0 ] && { [ -s $D/raft_s0_samples.jsonl ] || python future/13_monitor/features.py --model $ck/model --split $s --out $D/raft_s0 --hidden --samples 5; }
      rm -rf $ck/model
    fi
    # RAFT + counterfactual case training (CCT, the proposed method): eligible turns renamed with p = 0.5
    ck=$K/split$s/cct_s$seed
    need=($D/cct_s${seed}_none.jsonl); for m in $RAFT_MEMS; do need+=($D/cct_s${seed}_$m.jsonl); done
    if missing "${need[@]}"; then
      train $ck $VQA5 --seed $seed $X --rag-train $O/rag/train_split$s.jsonl --cct 0.5
      inf $D/cct_s${seed}_none.jsonl "" $ck/model
      for m in $RAFT_MEMS; do inf $D/cct_s${seed}_$m.jsonl $O/rag/test_${m}_split$s.jsonl $ck/model; done
      rm -rf $ck/model
    fi
  done
done
# ---- 4) in-distribution reference: RAFT on all categories (SFT reference = plan 08 vqa_e5_s*) ----
D=$O/full; mkdir -p $D
for seed in 0 1 2; do
  ck=$K/full/raft_s$seed
  if missing $D/raft_s${seed}_none.jsonl $D/raft_s${seed}_full.jsonl $D/raft_s${seed}_full_nd.jsonl; then
    train $ck $VQA5 --seed $seed --rag-train $O/rag/train_full.jsonl
    inf $D/raft_s${seed}_none.jsonl "" $ck/model
    inf $D/raft_s${seed}_full.jsonl $O/rag/test_full_full.jsonl $ck/model
    inf $D/raft_s${seed}_full_nd.jsonl $O/rag/test_full_nd_full.jsonl $ck/model
    rm -rf $ck/model
  fi
done
for seed in 0 1 2; do
  ck=$K/full/cct_s$seed
  if missing $D/cct_s${seed}_none.jsonl $D/cct_s${seed}_full_nd.jsonl; then
    train $ck $VQA5 --seed $seed --rag-train $O/rag/train_full.jsonl --cct 0.5
    inf $D/cct_s${seed}_none.jsonl "" $ck/model
    inf $D/cct_s${seed}_full_nd.jsonl $O/rag/test_full_nd_full.jsonl $ck/model
    rm -rf $ck/model
  fi
done
echo "plan 13 GPU part done $(date)"
