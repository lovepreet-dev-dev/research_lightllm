# Final CPU stage: escalation analysis + all tables/figures.
set -euo pipefail
bash scripts/exp/e5_escalation.sh
python scripts/eval_report.py outputs/e1/zs_*.jsonl outputs/e2/teacher.jsonl $(ls outputs/e4/*.jsonl outputs/e4c/*.jsonl | grep -v long) \
  --heldout ~/data/agri_llava/heldout_categories.json --json-out outputs/report_all.json
python scripts/make_paper.py --out paper_assets
