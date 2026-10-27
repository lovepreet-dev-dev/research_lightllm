# workq: judge all prediction files (idempotent), then the analysis.
set -euo pipefail
python future/07_llm_judge/judge.py
python future/07_llm_judge/analysis.py
