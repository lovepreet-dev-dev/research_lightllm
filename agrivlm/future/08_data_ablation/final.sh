# Stage 2 (workq): test runs, 3 seeds each. Idempotent (student_run skips finished predictions).
source scripts/exp/lib.sh
N=$(python -c "import json;print(json.load(open('outputs/f08_val/best.json'))['best_epochs'])")
echo "VQA-only epochs chosen on validation: $N"
for s in 0 1 2; do
  STUDENT_EPOCHS=2  student_run f08 vqa_e2_s$s  0 --seed $s --sources vqa
  [ "$N" = 2 ] || STUDENT_EPOCHS=$N student_run f08 vqa_e${N}_s$s 0 --seed $s --sources vqa
  STUDENT_EPOCHS=2  student_run f08 inst_e2_s$s 0 --seed $s --sources instruct
done
