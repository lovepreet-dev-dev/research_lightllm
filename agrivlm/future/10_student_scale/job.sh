# Plan 10 (workq, idempotent): does paper 1 hold for a 2B student? InternVL3-2B-hf (Qwen2.5-1.5B LM, same
# tokenizer as the teacher) trained with the 1B recipe unchanged (lr 2e-5, 2 epochs, batch 8x2, frozen ViT).
# Runs, 3 seeds each: SFT, offline RKL+CB (pre-registered method), on-policy RKL+CB. Each model is also
# scored on AgMMU (forgetting) and, for on-policy runs, WiSE-FT alpha=0.5 (the paper's deployed setting).
source scripts/exp/lib.sh
STUDENT=OpenGVLab/InternVL3-2B-hf
P=f10; O=outputs/$P; mkdir -p $O/wise cache/$P ckpt/$P
agmmu() { [ -s $2 ] || python scripts/eval_agmmu.py $1 --out $2; }
# run2b <name> <keep:0|1> [train.py args...]: train, VQA test (short + long prompt), AgMMU, WiSE for gkd runs
run2b() {
  local name=$1 keep=$2; shift 2
  local ck=ckpt/$P/$name pred=$O/$name.jsonl
  if [ -s $pred ] && [ -s $O/${name}_agmmu.jsonl ] && { [[ $name != gkd* ]] || [ -s $O/wise/${name}_a0.5_agmmu.jsonl ]; }; then
    echo "skip $name"; return; fi
  echo "=== $name: $* ($(date))"
  [ -f $ck/done.json ] || python scripts/train.py --model $STUDENT --out $ck $STUDENT_TRAIN --epochs 2 "$@"
  [ -s $pred ] || { python scripts/infer_vqa.py --model $ck/model --out $pred.tmp --batch-size 32 && mv $pred.tmp $pred; }
  [ -s $O/$name.long.jsonl ] || python scripts/infer_vqa.py --model $ck/model --out $O/$name.long.jsonl --batch-size 16 \
    --no-short-prompt --max-new-tokens 128 || true
  agmmu "--model $ck/model" $O/${name}_agmmu.jsonl
  if [[ $name == gkd* ]]; then
    local w=ckpt/$P/wise_$name n=${name}_a0.5
    if [ ! -s $O/wise/${n}_vqa.jsonl ] || [ ! -s $O/wise/${n}_agmmu.jsonl ]; then
      [ -f $w/model.safetensors ] || [ -f $w/model.safetensors.index.json ] || \
        python future/05_wise_ft/interpolate.py --zs $STUDENT --ft $ck/model --alpha 0.5 --out $w
      [ -s $O/wise/${n}_vqa.jsonl ] || { python scripts/infer_vqa.py --model $w --batch-size 32 --out $O/wise/${n}_vqa.jsonl.tmp \
        && mv $O/wise/${n}_vqa.jsonl.tmp $O/wise/${n}_vqa.jsonl; }
      agmmu "--model $w" $O/wise/${n}_agmmu.jsonl
      rm -rf $w
    fi
  fi
  [ "$keep" = 1 ] || rm -rf $ck/model
}
if [ ! -f $O/.smoke_ok ]; then   # memory check at the real batch size + a tiny end-to-end pass
  S=ckpt/$P/smoke; rm -rf $S
  python scripts/train.py --model $STUDENT --limit 64 --max-steps 3 --batch-size 8 --grad-accum 1 --out $S \
    --kd-cache cache/e3/teacher --kd-kind rkl --class-balanced 0.999
  python scripts/infer_vqa.py --model $S/model --limit 16 --out $O/smoke.jsonl
  python scripts/eval_agmmu.py --model $S/model --limit 8 --out $O/smoke_agmmu.jsonl
  rm -rf $S $O/smoke*; touch $O/.smoke_ok
fi
[ -s $O/zs_internvl3_2b.jsonl ] || { python scripts/infer_vqa.py --model $STUDENT --out $O/zs.tmp --batch-size 32 && mv $O/zs.tmp $O/zs_internvl3_2b.jsonl; }
agmmu "--model $STUDENT" $O/zs_internvl3_2b_agmmu.jsonl
run2b sft_s0 1 --seed 0
SAMPLES=cache/$P/student_samples.jsonl
[ -s $SAMPLES ] || python scripts/gen_student.py --model ckpt/$P/sft_s0/model --out $SAMPLES --seed 0
[ -f cache/$P/teacher_on_student/stats.json ] || python scripts/cache_teacher.py --model $TEACHER \
  --adapter ckpt/e2/teacher/adapter --student-samples $SAMPLES --out cache/$P/teacher_on_student --top-k 64 --batch-size 8
rm -rf ckpt/$P/sft_s0/model
KO="--kd-cache cache/e3/teacher --kd-kind rkl --class-balanced 0.999"
KG="--student-samples $SAMPLES --kd-cache cache/e3/teacher,cache/$P/teacher_on_student --kd-kind rkl --class-balanced 0.999"
for s in 0 1 2; do
  run2b gkd_rkl_cb_s$s 0 --seed $s $KG
  [ $s = 0 ] || run2b sft_s$s 0 --seed $s
done
for s in 0 1 2; do run2b rkl_cb_s$s 0 --seed $s $KO; done
python future/10_student_scale/analysis.py
