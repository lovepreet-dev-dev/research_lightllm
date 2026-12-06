# Plan 09, one replication split (SPLIT=1 or 2): exactly the E4b pipeline (scripts/exp/e4b_heldout.sh) with
# a different random 20% of categories held out. Idempotent: a resume job skips finished steps.
# SFT and on-policy seed-0 models are KEPT (paper 3 open-set detectors, RAG new-disease test).
source scripts/exp/lib.sh
: "${SPLIT:?set SPLIT=1|2}"
P=f09/split$SPLIT
HELD=$HOME/data/agri_llava/heldout_categories_split$SPLIT.json
[ -s $HELD ] || python future/09_heldout_replication/make_split.py $SPLIT
X="--exclude-categories $HELD"
mkdir -p outputs/$P cache/$P ckpt/$P
if [ ! -f outputs/$P/.smoke_ok ]; then     # 3-step end-to-end check before the long run
  S=outputs/$P/smoke; rm -rf $S; mkdir -p $S
  python scripts/train.py --model $TEACHER --lora --limit 32 --max-steps 2 --batch-size 2 --grad-accum 1 $X --out $S/t
  python scripts/train.py --model $STUDENT --limit 32 --max-steps 2 --batch-size 8 --grad-accum 1 $X --out $S/s
  python scripts/infer_vqa.py --model $S/s/model --limit 8 --out $S/p.jsonl
  rm -rf $S; touch outputs/$P/.smoke_ok
fi
[ -f ckpt/$P/teacher/done.json ] || python scripts/train.py --model $TEACHER --lora --lr 1e-4 --epochs 2 \
  --batch-size 2 --grad-accum 8 $X --out ckpt/$P/teacher
[ -s outputs/$P/teacher.jsonl ] || { python scripts/infer_vqa.py --model $TEACHER --adapter ckpt/$P/teacher/adapter \
  --out outputs/$P/teacher.jsonl.tmp --batch-size 8 && mv outputs/$P/teacher.jsonl.tmp outputs/$P/teacher.jsonl; }
[ -f cache/$P/teacher/stats.json ] || python scripts/cache_teacher.py --model $TEACHER --adapter ckpt/$P/teacher/adapter \
  --out cache/$P/teacher --top-k 64 --batch-size 8 $X
student_run $P sft_s0 1 --seed 0 $X
SAMPLES=cache/$P/student_samples.jsonl
[ -s $SAMPLES ] || python scripts/gen_student.py --model ckpt/$P/sft_s0/model --out $SAMPLES --seed 0 $X
[ -f cache/$P/teacher_on_student/stats.json ] || python scripts/cache_teacher.py --model $TEACHER \
  --adapter ckpt/$P/teacher/adapter --student-samples $SAMPLES --out cache/$P/teacher_on_student --top-k 64 --batch-size 8 $X
K="--student-samples $SAMPLES --kd-cache cache/$P/teacher,cache/$P/teacher_on_student --kd-kind rkl --class-balanced 0.999"
for s in 0 1 2; do
  [ $s = 0 ] || student_run $P sft_s$s 0 --seed $s $X
  student_run $P gkd_rkl_cb_s$s $([ $s = 0 ] && echo 1 || echo 0) --seed $s $X $K   # seed 0 kept: paper 3 + RAG
done
python scripts/eval_report.py outputs/$P/*_s[0-9].jsonl outputs/$P/teacher.jsonl --heldout $HELD --json-out outputs/$P/report.json
