# E7: low-data study. VQA supervision reduced to a nested random fraction F of training images
# (instruction data kept, as in E4b). Teacher, caches and students all see only that subset.
# SFT vs ours-v2 (on-policy RKL + CB), 3 seeds; full test set. Run with F=0.1 / 0.25 / 0.5.
source scripts/exp/lib.sh
: "${F:?set F, e.g. 0.25}"
T=e7/f$F; X="--vqa-fraction $F"
mkdir -p outputs/$T cache/$T
[ -f ckpt/$T/teacher/done.json ] || python scripts/train.py --model $TEACHER --lora --lr 1e-4 --epochs ${TEACHER_EPOCHS:-2} \
  --batch-size 2 --grad-accum 8 $X --out ckpt/$T/teacher
[ -s outputs/$T/teacher.jsonl ] || { python scripts/infer_vqa.py --model $TEACHER --adapter ckpt/$T/teacher/adapter \
  --out outputs/$T/teacher.jsonl.tmp --batch-size 8 && mv outputs/$T/teacher.jsonl.tmp outputs/$T/teacher.jsonl; }
[ -f cache/$T/teacher/stats.json ] || python scripts/cache_teacher.py --model $TEACHER --adapter ckpt/$T/teacher/adapter \
  --out cache/$T/teacher --top-k 64 --batch-size 8 $X
student_run $T sft_s0 1 --seed 0 $X
SAMPLES=cache/$T/student_samples.jsonl
[ -s $SAMPLES ] || python scripts/gen_student.py --model ckpt/$T/sft_s0/model --out $SAMPLES --seed 0 $X
[ -f cache/$T/teacher_on_student/stats.json ] || python scripts/cache_teacher.py --model $TEACHER \
  --adapter ckpt/$T/teacher/adapter --student-samples $SAMPLES --out cache/$T/teacher_on_student --top-k 64 --batch-size 8 $X
K="--student-samples $SAMPLES --kd-cache cache/$T/teacher,cache/$T/teacher_on_student --kd-kind rkl --class-balanced 0.999"
for s in 0 1 2; do
  [ $s = 0 ] || student_run $T sft_s$s 0 --seed $s $X
  student_run $T gkd_rkl_cb_s$s 0 --seed $s $X $K
done
rm -rf ckpt/$T/sft_s0/model
python scripts/eval_report.py outputs/$T/*.jsonl --heldout $HELD --json-out outputs/$T/report.json
