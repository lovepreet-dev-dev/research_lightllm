#!/bin/bash
# Submit plan 08 on the NITJ HPC (run from ~/agrivlm): one main GPU job + one resume job if needed.
#   bash future/08_data_ablation/run.sh [afterany:<jobid>]   # optional dependency
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; D=${1:+-W depend=$1}; P=future/08_data_ablation
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f08_main $R $D -o logs/ -v EXP=$P/rest.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
B=$($Q -N f08_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/rest.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
echo "submitted: main $A -> resume-if-needed $B"
