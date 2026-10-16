# Sourced by every PBS job:  source scripts/hpc/env.sh [gpu|cpu]
# ── EDIT ONCE: how your Python environment is activated on the NITJ HPC ──
#   conda:  source ~/miniconda3/bin/activate agrivlm
#   venv:   source ~/agrivlm-venv/bin/activate
AGRIVLM_ACTIVATE="${AGRIVLM_ACTIVATE:-source $HOME/miniconda3/bin/activate agrivlm}"

cd "${PBS_O_WORKDIR:-$PWD}"
set +u                       # conda/venv activate scripts read unset variables
eval "$AGRIVLM_ACTIVATE"
set -euo pipefail
# Model downloads and the HF cache live with the project, not in $HOME (quota).
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p logs outputs
echo "job ${PBS_JOBID:-local} on $(hostname) at $(date)"
if [ "${1:-gpu}" = "gpu" ]; then
  nvidia-smi -L || true
  python scripts/hpc/check_env.py     # stops unless exactly one GPU instance is visible
fi
