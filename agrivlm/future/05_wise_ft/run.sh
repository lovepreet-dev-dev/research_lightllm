#!/bin/bash
# Submit plan 05 from ~/agrivlm on the HPC: one GPU job (interpolate -> evaluate -> analysis).
set -euo pipefail
/opt/pbs/bin/qsub -N f05_wise -o logs/ -l walltime=24:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb \
  -v EXP=future/05_wise_ft/job.sh,MIN_GIB=20,MAX_WAIT_MIN=1440 scripts/hpc/run_gpu.pbs
