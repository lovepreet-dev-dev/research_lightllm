#!/bin/bash
# Submit plan 09 (run from ~/agrivlm): split 1, split 2 (one 47 h job each, ~23 h expected), then one resume
# job that re-runs both idempotently, then the CPU analysis. GPU jobs are chained (one GPU instance per user).
#   bash future/09_heldout_replication/run.sh [afterany:<jobid>]
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs; D=${1:+-W depend=$1}; P=future/09_heldout_replication
R="-l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f09_split1 $R $D -o logs/ -v EXP=$P/split.sh,SPLIT=1,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
B=$($Q -N f09_split2 $R -W depend=afterany:$A -o logs/ -v EXP=$P/split.sh,SPLIT=2,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
C=$($Q -N f09_resume $R -W depend=afterany:$B -o logs/ -v EXP=$P/resume.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
E=$($Q -N f09_analysis -l select=1:ncpus=1:mem=8gb -W depend=afterany:$C -o logs/ -v EXP=$P/analysis.sh scripts/hpc/cpu_job.pbs)
echo "submitted: split1 $A -> split2 $B -> resume $C -> analysis $E"
echo "last GPU job: $C"
