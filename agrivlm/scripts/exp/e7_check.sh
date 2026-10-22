# cpuq: unit tests + training-turn counts per VQA fraction.
set -euo pipefail
python -m pytest -q tests/test_data.py
python - <<'PY'
from collections import Counter
from agrivlm.data import build_train_pairs
for f in (0.1, 0.25, 0.5, 1.0):
    p = [x for x in build_train_pairs("~/data/agri_llava", ["vqa"], vqa_fraction=f)]
    print(f"fraction {f}: {len(p)} VQA turns, {len({x['image'] for x in p})} images, "
          f"{len({x['category'] for x in p})} categories, {dict(Counter(x['answer_type'] for x in p))}")
PY
