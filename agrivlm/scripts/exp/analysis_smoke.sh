set -euo pipefail
python scripts/escalation.py --student outputs/e1/zs_internvl3_1b.jsonl --teacher outputs/e1/zs_qwen25vl_7b.jsonl \
  --heldout ~/data/agri_llava/heldout_categories.json --out /tmp/$USER-esc_smoke.json
python scripts/make_paper.py --out /tmp/$USER-paper_smoke --reference zs_internvl3_1b
cat /tmp/$USER-paper_smoke/table_main.md
rm -rf /tmp/$USER-esc_smoke.json /tmp/$USER-paper_smoke
