#!/bin/bash
# Submit plan 10 (run from ~/agrivlm): main 47 h job + idempotent resume job. Needs a >=44 GiB slice (3g.47gb):
# the 2B student with full fine-tuning at batch 8 is expected to need ~30-40 GiB.
#   bash future/10_student_scale/run.sh [afterany:<jobid>]
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; D=${1:+-W depend=$1}; P=future/10_student_scale
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f10_main $R $D -o logs/ -v EXP=$P/job.sh,MIN_GIB=44,MAX_WAIT_MIN=1440 $W)
B=$($Q -N f10_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/job.sh,MIN_GIB=44,MAX_WAIT_MIN=1440 $W)
echo "submitted: main $A -> resume $B"
