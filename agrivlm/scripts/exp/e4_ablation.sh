# E4: student distillation ablation (seed 0), then extra seeds for the headline rows.
source scripts/exp/lib.sh
C="--kd-cache cache/e3/teacher"
student_run e4 sft_s0      1 --seed 0
student_run e4 sft_cb_s0   0 --seed 0 --class-balanced 0.999
# "Ours" = RKL + class-balanced weights, fixed before seeing results (no test-set selection);
# its seed-0 checkpoint is kept for the deployment benchmarks (E6).
student_run e4 rkl_cb_s0 1 --seed 0 $C --kd-kind rkl --class-balanced 0.999
for k in fkl rkl skl srkl; do
  student_run e4 ${k}_s0    0 --seed 0 $C --kd-kind $k
  [ $k = rkl ] || student_run e4 ${k}_cb_s0 0 --seed 0 $C --kd-kind $k --class-balanced 0.999
done
python scripts/eval_report.py outputs/e4/*_s0.jsonl --heldout $HELD --json-out outputs/e4/report_s0.json
