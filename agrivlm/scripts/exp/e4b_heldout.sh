# E4b: held-out-category setting. 20% of pest/disease categories are removed from all VQA training
# (teacher LoRA, caches, student samples, students); test reports seen vs unseen.
# Methods: SFT vs ours-v2 (on-policy RKL + class-balanced), 3 seeds each.
source scripts/exp/lib.sh
X="--exclude-categories $HELD"
mkdir -p outputs/e4b cache/e4b
[ -f ckpt/e4b/teacher/done.json ] || python scripts/train.py --model $TEACHER --lora --lr 1e-4 --epochs ${TEACHER_EPOCHS:-2} \
  --batch-size 2 --grad-accum 8 $X --out ckpt/e4b/teacher
[ -s outputs/e4b/teacher.jsonl ] || { python scripts/infer_vqa.py --model $TEACHER --adapter ckpt/e4b/teacher/adapter \
  --out outputs/e4b/teacher.jsonl.tmp --batch-size 8 && mv outputs/e4b/teacher.jsonl.tmp outputs/e4b/teacher.jsonl; }
[ -f cache/e4b/teacher/stats.json ] || python scripts/cache_teacher.py --model $TEACHER --adapter ckpt/e4b/teacher/adapter \
  --out cache/e4b/teacher --top-k 64 --batch-size 8 $X
student_run e4b sft_s0 1 --seed 0 $X
SAMPLES=cache/e4b/student_samples.jsonl
[ -s $SAMPLES ] || python scripts/gen_student.py --model ckpt/e4b/sft_s0/model --out $SAMPLES --seed 0 $X
[ -f cache/e4b/teacher_on_student/stats.json ] || python scripts/cache_teacher.py --model $TEACHER \
  --adapter ckpt/e4b/teacher/adapter --student-samples $SAMPLES --out cache/e4b/teacher_on_student --top-k 64 --batch-size 8 $X
K="--student-samples $SAMPLES --kd-cache cache/e4b/teacher,cache/e4b/teacher_on_student --kd-kind rkl --class-balanced 0.999"
for s in 0 1 2; do
  [ $s = 0 ] || student_run e4b sft_s$s 0 --seed $s $X
  student_run e4b gkd_rkl_cb_s$s 0 --seed $s $X $K
done
rm -rf ckpt/e4b/sft_s0/model
python scripts/eval_report.py outputs/e4b/*.jsonl --heldout $HELD --json-out outputs/e4b/report.json
