#!/bin/bash
# Submit plan 13 (run from ~/agrivlm). Optional parent job: the chain waits for it (e.g. the embedding probe).
#   bash future/13_monitor/run.sh [<parent jobid>]
# select_view (cpuq) -> main 47 h GPU job -> resume GPU job -> CPU analysis.
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; P=future/13_monitor
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
V=$($Q -N f13_view -l walltime=01:00:00 -l select=1:ncpus=1:mem=8gb ${1:+-W depend=afterany:$1} -o logs/ \
     -v EXP=$P/select_view.sh scripts/hpc/cpu_job.pbs)
A=$($Q -N f13_main $R -W depend=afterok:$V -o logs/ -v EXP=$P/job.sh,MIN_GIB=20,MAX_WAIT_MIN=1440 $W)
B=$($Q -N f13_resume $R -W depend=afterany:$A -o logs/ -v EXP=$P/job.sh,MIN_GIB=20,MAX_WAIT_MIN=1440 $W)
C=$($Q -N f13_analysis -l walltime=04:00:00 -l select=1:ncpus=1:mem=8gb -W depend=afterany:$B -o logs/ \
     -v EXP=$P/analysis.sh scripts/hpc/cpu_job.pbs)
echo "submitted: view $V -> main $A -> resume $B -> analysis $C"
