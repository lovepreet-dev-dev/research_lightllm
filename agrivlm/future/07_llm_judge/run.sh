#!/bin/bash
# Submit plan 07 from ~/agrivlm: CPU download of the judge, then one GPU job (after an optional dependency).
set -euo pipefail
Q=/opt/pbs/bin/qsub; P=future/07_llm_judge
A=$($Q -N f07_download -o logs/ -l walltime=06:00:00 -l select=1:ncpus=2:mem=8gb -v EXP=$P/download.sh scripts/hpc/cpu_job.pbs)
DEP="afterok:$A${1:+,$1}"
B=$($Q -N f07_judge -o logs/ -l walltime=24:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb -W depend=$DEP -v EXP=$P/job.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 scripts/hpc/run_gpu.pbs)
echo "submitted: download $A -> judge $B"
