#!/bin/bash
# Submit plan 06 from ~/agrivlm on the HPC: one 47 h GPU job + one resume job.
set -euo pipefail
Q=/opt/pbs/bin/qsub; P=future/06_robustness; D=${1:+-W depend=$1}
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f06_main $R $D -o logs/ -v EXP=$P/job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 scripts/hpc/run_gpu.pbs)
B=$($Q -N f06_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 scripts/hpc/run_gpu.pbs)
echo "submitted: main $A -> resume $B"
