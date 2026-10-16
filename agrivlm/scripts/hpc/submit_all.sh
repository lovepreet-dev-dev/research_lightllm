#!/usr/bin/env bash
# Submit the whole Phase II pipeline with PBS dependencies (each step waits for the
# previous one to succeed). One GPU job runs at a time, respecting the one-GPU-instance
# rule. Run from the agrivlm/ directory:  bash scripts/hpc/submit_all.sh
set -euo pipefail
H=scripts/hpc
prep=$(qsub $H/01_prepare_data.pbs)
base=$(qsub -W depend=afterok:$prep $H/02_baselines.pbs)
lora=$(qsub -W depend=afterok:$base $H/03_teacher_lora.pbs)
cache=$(qsub -W depend=afterok:$lora $H/04_cache_teacher.pbs)
prev=$cache
for spec in "KIND=ce" "KIND=fkl" "KIND=rkl" "KIND=skl" "KIND=srkl" "KIND=rkl,RARE=0.999"; do
  prev=$(qsub -W depend=afterok:$prev -v "$spec" $H/05_student_kd.pbs)
  echo "E4 $spec -> $prev"
done
dep=$(qsub -W depend=afterok:$prev -v STUDENT=outputs/student_rkl/final $H/06_deploy.pbs)
echo "submitted: prepare=$prep baselines=$base lora=$lora cache=$cache ... deploy=$dep"
