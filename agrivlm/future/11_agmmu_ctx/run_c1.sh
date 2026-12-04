#!/bin/bash
# Submit paper-2 C1 (run from ~/agrivlm): one GPU job (+ resume), optionally after another job.
#   bash future/11_agmmu_ctx/run_c1.sh [afterany:<jobid>]
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; D=${1:+-W depend=$1}; P=future/11_agmmu_ctx
R="-l walltime=24:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N p2_c1 $R $D -o logs/ -v EXP=$P/c1_job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
B=$($Q -N p2_c1_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/c1_job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
echo "submitted: C1 $A -> resume $B"
