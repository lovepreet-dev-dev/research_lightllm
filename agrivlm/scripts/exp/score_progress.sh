# cpuq: score whatever predictions exist so far.
set -euo pipefail
python scripts/eval_report.py outputs/e1/zs_internvl3_1b.jsonl outputs/e2/teacher.jsonl \
  $(ls outputs/e4/*.jsonl outputs/e4b/*.jsonl 2>/dev/null | grep -v long) \
  --heldout ~/data/agri_llava/heldout_categories.json | grep -E "^run|official"
