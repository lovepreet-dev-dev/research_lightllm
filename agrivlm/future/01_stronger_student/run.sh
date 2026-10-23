#!/bin/bash
# Submit plan 01 on the NITJ HPC (run from ~/agrivlm). Uses as few, as long jobs as the 48 h cap
# allows: one main job does grid -> final -> compare; one continuation job resumes it only if needed.
#   bash future/01_stronger_student/run.sh [afterany:<jobid>]   # optional dependency
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; D=${1:+-W depend=$1}; P=future/01_stronger_student
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f01_main $R $D -o logs/ -v EXP=$P/rest.sh,MIN_GIB=35 $W)
B=$($Q -N f01_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/rest.sh,MIN_GIB=35 $W)
echo "submitted: main $A -> resume-if-needed $B"
