#!/bin/bash
# Submit plan 13 (run from ~/agrivlm after select_view.py wrote outputs/f13/view.json):
# main 47 h GPU job -> resume job -> CPU analysis.   bash future/13_monitor/run.sh [afterany:<jobid>]
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; P=future/13_monitor
VIEW=$(grep -o '"view": "[a-z_]*"' outputs/f13/view.json | head -1 | cut -d'"' -f4)
[ -n "$VIEW" ] || { echo "no view chosen yet (run select_view.py)"; exit 1; }
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f13_main $R ${1:+-W depend=$1} -o logs/ -v EXP=$P/job.sh,VIEW=$VIEW,MIN_GIB=20,MAX_WAIT_MIN=1440 $W)
B=$($Q -N f13_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/job.sh,VIEW=$VIEW,MIN_GIB=20,MAX_WAIT_MIN=1440 $W)
C=$($Q -N f13_analysis -l walltime=04:00:00 -l select=1:ncpus=1:mem=8gb -W depend=afterany:$B -o logs/ \
     -v EXP=$P/analysis.sh scripts/hpc/cpu_job.pbs)
echo "view=$VIEW  submitted: main $A -> resume $B -> analysis $C"
