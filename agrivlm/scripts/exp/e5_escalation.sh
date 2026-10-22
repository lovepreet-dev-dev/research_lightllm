# E5 (cpuq): escalation analysis for every student prediction file against the tuned teacher.
set -euo pipefail
HELD=$HOME/data/agri_llava/heldout_categories.json
mkdir -p outputs/e5
for f in outputs/e1/zs_internvl3_1b.jsonl outputs/e4/*_s[0-9].jsonl outputs/e4c/*_s[0-9].jsonl outputs/e4b/*_s[0-9].jsonl; do
  [ -s "$f" ] || continue
  case $f in *.long.jsonl) continue;; esac
  echo "== $f"
  python scripts/escalation.py --student $f --teacher outputs/e2/teacher.jsonl --heldout $HELD \
    --out outputs/e5/$(basename $(dirname $f))_$(basename $f .jsonl).json
done
