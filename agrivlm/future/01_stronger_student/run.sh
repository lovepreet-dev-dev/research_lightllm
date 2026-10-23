#!/bin/bash
# Submit plan 01 on the NITJ HPC (run from ~/agrivlm). GPU stages run strictly one after another.
#   bash future/01_stronger_student/run.sh [afterany:<jobid>]   # optional dependency on a running job
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; D=${1:+-W depend=$1}
P=future/01_stronger_student
G1=$($Q -N f01_grid_1 -o logs/ -l walltime=47:00:00 $D -v EXP=$P/grid.sh,MIN_GIB=35 $W)
G2=$($Q -N f01_grid_2 -o logs/ -l walltime=47:00:00 -W depend=afterany:$G1 -v EXP=$P/grid.sh,MIN_GIB=35 $W)
F1=$($Q -N f01_final_1 -o logs/ -l walltime=47:00:00 -W depend=afterok:$G2 -v EXP=$P/final.sh,MIN_GIB=35 $W)
F2=$($Q -N f01_final_2 -o logs/ -l walltime=47:00:00 -W depend=afterany:$F1 -v EXP=$P/final.sh,MIN_GIB=35 $W)
C=$($Q -N f01_compare -o logs/ -l walltime=01:00:00 -W depend=afterok:$F2 -v EXP=$P/compare.sh scripts/hpc/cpu_job.pbs)
echo "submitted: grid $G1 $G2 -> final $F1 $F2 -> compare $C"
