# E4 seeds: 3 seeds for SFT, best KD and ours (KD + class-balanced). Set BEST_KD (e.g. rkl).
source scripts/exp/lib.sh
BEST_KD=${BEST_KD:-rkl}   # pre-registered choice (see PLAN.md), not picked on test results
C="--kd-cache cache/e3/teacher"
for s in 1 2; do
  student_run e4 sft_s$s                 0 --seed $s
  student_run e4 ${BEST_KD}_s$s          0 --seed $s $C --kd-kind $BEST_KD
  student_run e4 ${BEST_KD}_cb_s$s       0 --seed $s $C --kd-kind $BEST_KD --class-balanced 0.999
done
python scripts/eval_report.py outputs/e4/*.jsonl --heldout $HELD --json-out outputs/e4/report_all.json
