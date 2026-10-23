#!/bin/bash
# Submit plan 02 (CPU only) from ~/agrivlm on the HPC.
set -euo pipefail
/opt/pbs/bin/qsub -N f02_router -o logs/ -l walltime=02:00:00 -v EXP=future/02_learned_router/job.sh scripts/hpc/cpu_job.pbs
