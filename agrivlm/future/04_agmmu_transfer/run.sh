#!/bin/bash
# Submit plan 04 from ~/agrivlm on the HPC: CPU download -> one GPU job (all models + analysis).
set -euo pipefail
Q=/opt/pbs/bin/qsub; P=future/04_agmmu_transfer
A=$($Q -N f04_download -o logs/ -l walltime=06:00:00 -l select=1:ncpus=2:mem=8gb -v EXP=$P/download.sh scripts/hpc/cpu_job.pbs)
B=$($Q -N f04_eval -o logs/ -l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb -W depend=afterok:$A -v EXP=$P/evaluate.sh,MIN_GIB=20,MAX_WAIT_MIN=1440 scripts/hpc/run_gpu.pbs)
echo "submitted: download $A -> eval+analysis $B"
