#!/bin/bash
# GPU order agreed with the user on 2026-12-04 (run from ~/agrivlm; GPU jobs strictly serial):
#   RAG (plan 12) -> plan 09 split 2 -> resume (+ cpuq analysis) -> paper-2 C1 (+ resume).
# Split 1 already finished on 2026-12-05 (job 46999), so it is not resubmitted.
# Plan 10 (2B student) is deferred. Paper-3 and framework jobs will be appended when written.
set -euo pipefail
Q=/opt/pbs/bin/qsub; W=scripts/hpc/run_gpu.pbs
R="-l select=1:ncpus=4:ngpus=1:mem=32gb"
A=$($Q -N f12_rag $R -l walltime=47:00:00 -o logs/ -v EXP=future/12_rag/job.sh,MIN_GIB=20,MAX_WAIT_MIN=1440 $W)   # fits 1g.24gb (largest free slice still wins)
P=future/09_heldout_replication
C=$($Q -N f09_split2 $R -l walltime=47:00:00 -W depend=afterany:$A -o logs/ -v EXP=$P/split.sh,SPLIT=2,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
D=$($Q -N f09_resume $R -l walltime=47:00:00 -W depend=afterany:$C -o logs/ -v EXP=$P/resume.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
E=$($Q -N f09_analysis -l select=1:ncpus=1:mem=8gb -W depend=afterany:$D -o logs/ -v EXP=$P/analysis.sh scripts/hpc/cpu_job.pbs)
F=$($Q -N p2_c1 $R -l walltime=24:00:00 -W depend=afterany:$D -o logs/ -v EXP=future/11_agmmu_ctx/c1_job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
G=$($Q -N p2_c1_resume $R -l walltime=24:00:00 -W depend=afterany:$F -o logs/ -v EXP=future/11_agmmu_ctx/c1_job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 $W)
echo "RAG $A -> split2 $C -> resume $D (analysis $E) -> C1 $F -> C1 resume $G"
