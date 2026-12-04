"""Write the held-out category list for replication split K (same rule as E4b, which is split 0).

  python future/09_heldout_replication/make_split.py 1   # -> ~/data/agri_llava/heldout_categories_split1.json
"""
import json
import sys
from pathlib import Path

from agrivlm.data import (category_from_image, holdout_categories, iter_conversation_pairs,
                          load_conversations, load_vqa_bench)

k = int(sys.argv[1])
root = Path("~/data/agri_llava").expanduser()
vqa = root / "vqa"
test = load_vqa_bench(vqa / "agri_llava_vqa_test_question.jsonl", vqa / "agri_llava_vqa_test_answer.json")
train = [category_from_image(p["image"]) for p in iter_conversation_pairs(load_conversations(vqa / "agri_llava_vqa_train.json"))]
cats = {r["category"] for r in test} | set(train)
held = holdout_categories(cats, 0.2, seed=k)          # split 0 == heldout_categories.json (E4b)
if k == 0:
    assert held == set(json.loads((root / "heldout_categories.json").read_text())), "split-0 rule changed"
out = root / f"heldout_categories_split{k}.json"
out.write_text(json.dumps(sorted(held), indent=1))
ref = set(json.loads((root / "heldout_categories.json").read_text()))
print(f"split {k}: {len(held)} of {len(cats)} categories held out, overlap with split 0: {len(held & ref)}; "
      f"{sum(r['category'] in held for r in test)} test questions unseen -> {out}")
