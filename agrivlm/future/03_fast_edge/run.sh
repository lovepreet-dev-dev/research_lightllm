#!/bin/bash
# Submit plan 03 (CPU only, 4 cores) from ~/agrivlm on the HPC.
set -euo pipefail
/opt/pbs/bin/qsub -N f03_edge -o logs/ -l walltime=24:00:00 -l select=1:ncpus=4:mem=24gb -v EXP=future/03_fast_edge/job.sh scripts/hpc/cpu_job.pbs
