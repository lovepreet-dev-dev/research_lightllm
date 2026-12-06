# Plan 12 (workq, idempotent): RAG with the fine-tuning data as the retrieval database.
#  1) retrieval files (CLIP ViT-L/14)  2) choose source x k on validation with the zero-shot 1B model
#  3) test: every paper-1 model with and without RAG (no-RAG files already exist)  4) near-duplicate check
#  5) RAFT: student fine-tuned WITH retrieved context (3 seeds), tested with / without retrieval + AgMMU
#  6) analysis.
source scripts/exp/lib.sh
O=outputs/f12; V=outputs/f12_val; mkdir -p $O $V $O/rag cache/f12
S1B=OpenGVLab/InternVL3-1B-hf; T=Qwen/Qwen2.5-VL-7B-Instruct
inf() { # inf <out> <rag file> <bs> <model args...>
  local out=$1 rag=$2 bs=$3; shift 3
  [ -s $out ] || { python scripts/infer_vqa.py "$@" ${rag:+--rag $rag} --batch-size $bs --out $out.tmp && mv $out.tmp $out; }
}
if [ ! -f $O/.smoke_ok ]; then
  python future/12_rag/retrieve.py --limit 8 --out-dir $O/smoke
  python scripts/infer_vqa.py --model $S1B --rag $O/smoke/test_vqa_inst_k3.jsonl --limit 8 --out $O/smoke/p.jsonl
  python scripts/infer_vqa.py --model $T --adapter ckpt/e2/teacher/adapter --rag $O/smoke/test_vqa_inst_k5.jsonl --limit 4 --batch-size 4 --out $O/smoke/t.jsonl
  python future/12_rag/retrieve.py --limit 8 --out-dir $O/smoke --train-config vqa_inst_k3
  python scripts/train.py --model $S1B --limit 16 --max-steps 2 --batch-size 8 --grad-accum 1 --rag-train $O/smoke/train_vqa_inst_k3.jsonl --out $O/smoke/raft
  rm -rf $O/smoke; touch $O/.smoke_ok
fi
[ -s $O/rag/stats.json ] || python future/12_rag/retrieve.py --out-dir $O/rag
# --- validation grid (zero-shot 1B) ---
inf $V/none.jsonl "" 32 --model $S1B --split val
for src in vqa vqa_inst; do for k in 1 3 5; do
  inf $V/${src}_k$k.jsonl $O/rag/val_${src}_k$k.jsonl 32 --model $S1B --split val
done; done
python future/12_rag/select_config.py
B=$(python -c "import json;print(json.load(open('$V/best.json'))['best'])")
echo "chosen RAG configuration: $B"
# --- test: same checkpoints as the no-RAG files ---
declare -A M=(
  [zs1b]="--model $S1B"
  [sft_s0]="--model ckpt/e4/sft_s0/model" [sft_s1]="--model ckpt/f06/sft_s1/model" [sft_s2]="--model ckpt/f06/sft_s2/model"
  [ours_s0]="--model ckpt/e4c/gkd_rkl_cb_s0/model" [ours_s1]="--model ckpt/f06/ours_s1/model" [ours_s2]="--model ckpt/f06/ours_s2/model"
  [zs7b]="--model $T" [teacher]="--model $T --adapter ckpt/e2/teacher/adapter"
)
for k in zs1b sft_s0 sft_s1 sft_s2 ours_s0 ours_s1 ours_s2; do inf $O/${k}_rag.jsonl $O/rag/test_$B.jsonl 32 ${M[$k]}; done
for k in zs7b teacher; do inf $O/${k}_rag.jsonl $O/rag/test_$B.jsonl 4 ${M[$k]}; done   # bs 4: fits a 1g.24gb slice
for s in 0 1 2; do   # WiSE-FT alpha=0.5 of the on-policy students (paper's deployed model)
  n=wise_s$s; [ -s $O/${n}_rag.jsonl ] && continue
  ft=${M[ours_s$s]#--model }; w=ckpt/f12/$n
  [ -f $w/model.safetensors ] || python future/05_wise_ft/interpolate.py --ft $ft --alpha 0.5 --out $w
  inf $O/${n}_rag.jsonl $O/rag/test_$B.jsonl 32 --model $w; rm -rf $w
done
# --- near-duplicate check: drop database images with similarity >= 0.95 to the query ---
for k in zs1b sft_s0 sft_s1 sft_s2 ours_s0 ours_s1 ours_s2; do inf $O/${k}_rag_nd.jsonl $O/rag/test_${B}_nd.jsonl 32 ${M[$k]}; done
# --- RAFT: retrieval-augmented fine-tuning, same recipe as SFT, every training turn gets its retrieved context
#     (database = same source, the turn's own image excluded) ---
[ -s $O/rag/train_$B.jsonl ] || python future/12_rag/retrieve.py --out-dir $O/rag --train-config $B
for s in 0 1 2; do
  ck=ckpt/f12/raft_s$s
  if [ -s $O/raft_s${s}_rag.jsonl ] && [ -s $O/raft_s${s}_norag.jsonl ] && [ -s $O/raft_s${s}_rag_nd.jsonl ] && [ -s $O/raft_s${s}_agmmu.jsonl ]; then continue; fi
  [ -f $ck/done.json ] || python scripts/train.py --model $S1B --out $ck $STUDENT_TRAIN --epochs 2 --seed $s --rag-train $O/rag/train_$B.jsonl
  inf $O/raft_s${s}_rag.jsonl $O/rag/test_$B.jsonl 32 --model $ck/model
  inf $O/raft_s${s}_norag.jsonl "" 32 --model $ck/model
  inf $O/raft_s${s}_rag_nd.jsonl $O/rag/test_${B}_nd.jsonl 32 --model $ck/model
  [ -s $O/raft_s${s}_agmmu.jsonl ] || python scripts/eval_agmmu.py --model $ck/model --out $O/raft_s${s}_agmmu.jsonl
  rm -rf $ck/model
done
python future/12_rag/analysis.py
