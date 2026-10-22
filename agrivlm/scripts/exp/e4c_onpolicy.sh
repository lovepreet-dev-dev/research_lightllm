# E4c: on-policy distillation (GKD-style, one frozen sampling round).
#  1) the SFT student samples its own answers on every training prompt
#  2) the tuned teacher scores those samples (top-k cache)
#  3) the student is trained on GT (CE + RKL on teacher-forced GT) + its samples (RKL only)
# Decided before results: ours-v2 = gkd_rkl_cb; ablations gkd_rkl (no CB) and sft_2x (compute control).
source scripts/exp/lib.sh
mkdir -p outputs/e4c cache/e4c
SAMPLES=cache/e4c/student_samples.jsonl
if [ ! -f outputs/e4c/.smoke_ok ]; then   # quick end-to-end check on 48 turns
  S=outputs/e4c/smoke; rm -rf $S; mkdir -p $S
  python scripts/gen_student.py --model ckpt/e4/sft_s0/model --out $S/samples.jsonl --limit 48 --batch-size 16
  python scripts/cache_teacher.py --model $TEACHER --adapter ckpt/e2/teacher/adapter --student-samples $S/samples.jsonl --out $S/cache
  python scripts/cache_teacher.py --model $TEACHER --adapter ckpt/e2/teacher/adapter --limit 48 --out $S/cache_gt
  python scripts/train.py --model $STUDENT --limit 48 --max-steps 3 --batch-size 8 --grad-accum 1 --out $S/student \
    --student-samples $S/samples.jsonl --kd-cache $S/cache_gt,$S/cache --kd-kind rkl --class-balanced 0.999 2>&1 | tail -5
  head -3 $S/samples.jsonl; rm -rf $S; touch outputs/e4c/.smoke_ok
fi
[ -s $SAMPLES ] || python scripts/gen_student.py --model ckpt/e4/sft_s0/model --out $SAMPLES --seed 0
[ -f cache/e4c/teacher_on_student/stats.json ] || python scripts/cache_teacher.py --model $TEACHER \
  --adapter ckpt/e2/teacher/adapter --student-samples $SAMPLES --out cache/e4c/teacher_on_student --top-k 64 --batch-size 8
cat cache/e4c/teacher_on_student/stats.json
K="--student-samples $SAMPLES --kd-cache cache/e3/teacher,cache/e4c/teacher_on_student --kd-kind rkl"
student_run e4c gkd_rkl_cb_s0 1 --seed 0 $K --class-balanced 0.999
student_run e4c gkd_rkl_s0    0 --seed 0 $K
STUDENT_EPOCHS=4 student_run e4c sft_2x_s0 0 --seed 0
for s in 1 2; do student_run e4c gkd_rkl_cb_s$s 0 --seed $s $K --class-balanced 0.999; done
python scripts/eval_report.py outputs/e4/sft_s*.jsonl outputs/e4c/*_s[0-9].jsonl --heldout $HELD --json-out outputs/e4c/report.json
