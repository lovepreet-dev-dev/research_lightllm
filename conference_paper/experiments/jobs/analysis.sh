# Analysis of whatever has finished (cpuq, minutes). Missing predictions are listed, not guessed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
E=../conference_paper/experiments
python $E/analyze.py
if [ -s outputs/conf_f/base.jsonl ] && ls outputs/conf_f/sft_s*.jsonl > /dev/null 2>&1; then python $E/analyze_readout.py outputs/conf_f; fi
