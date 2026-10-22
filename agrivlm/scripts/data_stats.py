"""Dataset statistics for the paper + the frozen held-out category list (E4b).

  python scripts/data_stats.py --root ~/data/agri_llava
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from agrivlm.data import (answer_type_of, category_from_image, holdout_categories,
                          iter_conversation_pairs, load_conversations, load_vqa_bench)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = Path(ap.parse_args().root).expanduser()
    vqa = root / "vqa"
    test = load_vqa_bench(vqa / "agri_llava_vqa_test_question.jsonl", vqa / "agri_llava_vqa_test_answer.json")
    train = list(iter_conversation_pairs(load_conversations(vqa / "agri_llava_vqa_train.json")))
    for p in train:
        p["category"] = category_from_image(p["image"])
        p["answer_type"] = answer_type_of(p["answer"])
    inst = list(iter_conversation_pairs(load_conversations(root / "instruct" / "agri_llava_instruction_tuning.json")))

    def missing(items, img_dir):
        return sum(not (img_dir / i["image"]).exists() for i in {i["image"]: i for i in items}.values())

    tc, rc = Counter(r["category"] for r in test), Counter(p["category"] for p in train)
    stats = {
        "test_questions": len(test), "test_by_type": Counter(r["answer_type"] for r in test),
        "test_images": len({r["image"] for r in test}), "test_categories": len(tc),
        "train_pairs": len(train), "train_by_type": Counter(p["answer_type"] for p in train),
        "train_images": len({p["image"] for p in train}), "train_categories": len(rc),
        "test_categories_not_in_train": sorted(set(tc) - set(rc)),
        "train_test_image_overlap": len({r["image"] for r in test} & {p["image"] for p in train}),
        "instruct_samples": len({(p["sample"]) for p in inst}), "instruct_pairs": len(inst),
        "missing_images": {"test": missing(test, vqa / "images"), "train": missing(train, vqa / "images"),
                           "instruct": missing(inst, root / "instruct" / "images")},
        "train_category_count_quantiles": sorted(rc.values())[:: max(1, len(rc) // 10)],
    }
    held = holdout_categories(set(tc) | set(rc), 0.2, seed=0)
    (root / "heldout_categories.json").write_text(json.dumps(sorted(held), indent=1))
    stats["heldout_categories"] = len(held)
    stats["heldout_test_questions"] = sum(r["category"] in held for r in test)
    out = json.dumps(stats, indent=1, default=dict)
    (root / "stats.json").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
