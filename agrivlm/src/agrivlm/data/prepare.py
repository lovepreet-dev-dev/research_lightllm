"""Build the processed splits every later step reads.

Outputs (all under ``out_dir``):

* ``train.jsonl``  — KD / fine-tuning pairs: VQA-Bench train (minus calibration images)
  plus the instruction-tuning conversations.
* ``calib.jsonl`` + ``calib_answers.json`` — held-out VQA-Bench *train* images, used only
  to choose the escalation threshold (never the test split).
* ``test.jsonl`` + ``test_answers.json`` — VQA-Bench test, each row flagged ``unseen``
  when its category never appears in training.
* ``class_counts.json`` — training pairs per category (for rare-class weighting).
* ``stats.json`` — counts, dropped rows, unseen categories.

Row schema: {id, question_id?, image (absolute path), question, answer, answer_type
(OPEN | CLOSED | DIALOG), category (None for instruction data), source, history}.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .agri_llava import (
    build_image_index, category_from_image, infer_answer_type, iter_conversation_pairs,
    load_vqa_bench, read_json, write_jsonl,
)

VQA_TRAIN = "agri_llava_vqa_train.json"
VQA_TEST_Q = "agri_llava_vqa_test_question.jsonl"
VQA_TEST_A = "agri_llava_vqa_test_answer.json"
INSTRUCT = "agri_llava_instruction_tuning.json"


def _official_answers(rows: list[dict]) -> list[dict]:
    return [{"question_id": r["question_id"], "image": Path(r["image"]).name,
             "answer": r["answer"], "answer_type": r["answer_type"]} for r in rows]


def prepare(vqa_dir: str | Path, out_dir: str | Path, instruct_dir: str | Path | None = None,
            calib_fraction: float = 0.1, max_history: int = 2, seed: int = 0,
            limit: int | None = None, instruct_file: str = INSTRUCT) -> dict:
    """Read the raw downloads, write the processed splits, return the stats dict.

    ``limit`` keeps only the first N rows of each source — for smoke tests.
    """
    vqa_dir, out_dir = Path(vqa_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"dropped_missing_image": Counter()}
    vqa_images = build_image_index(vqa_dir)

    def resolve(name: str, index: dict[str, str], source: str) -> str | None:
        path = index.get(Path(name).name)
        if path is None:
            stats["dropped_missing_image"][source] += 1
        return path

    # ---- VQA-Bench train -> train + calibration, split by image (no image leaks) ----
    vqa_train = list(iter_conversation_pairs(read_json(vqa_dir / VQA_TRAIN), max_history=0))
    if limit:
        vqa_train = vqa_train[:limit]
    images = sorted({p["image"] for p in vqa_train})
    rng = random.Random(seed)
    rng.shuffle(images)
    calib_images = set(images[:int(round(calib_fraction * len(images)))])

    train_rows, calib_rows = [], []
    for i, p in enumerate(vqa_train):
        path = resolve(p["image"], vqa_images, "vqa_train")
        if path is None:
            continue
        row = {"id": f"vqa_train:{i}", "image": path, "question": p["question"],
               "answer": p["answer"], "answer_type": infer_answer_type(p["answer"]),
               "category": category_from_image(p["image"]), "source": "vqa_train",
               "history": []}
        (calib_rows if p["image"] in calib_images else train_rows).append(row)
    for qid, row in enumerate(calib_rows):
        row["question_id"] = qid
        row["id"] = f"calib:{qid}"

    # ---- Instruction-tuning conversations (multi-turn, no category) ----
    n_instruct = 0
    if instruct_dir is not None:
        instruct_dir = Path(instruct_dir)
        inst_images = build_image_index(instruct_dir)
        samples = read_json(instruct_dir / instruct_file)
        pairs = list(iter_conversation_pairs(samples, max_history=max_history))
        if limit:
            pairs = pairs[:limit]
        for i, p in enumerate(pairs):
            path = resolve(p["image"], inst_images, "instruct")
            if path is None:
                continue
            train_rows.append({"id": f"instruct:{i}", "image": path, "question": p["question"],
                               "answer": p["answer"], "answer_type": "DIALOG",
                               "category": None, "source": "instruct",
                               "history": p["history"]})
            n_instruct += 1

    # ---- VQA-Bench test, with the unseen-category flag ----
    test = load_vqa_bench(vqa_dir / VQA_TEST_Q, vqa_dir / VQA_TEST_A)
    if limit:
        test = test[:limit]
    train_categories = {r["category"] for r in train_rows if r["category"]}
    test_rows = []
    for r in test:
        path = resolve(r["image"], vqa_images, "vqa_test")
        if path is None:
            continue
        test_rows.append({"id": f"test:{r['question_id']}", "question_id": r["question_id"],
                          "image": path, "question": r["question"], "answer": r["answer"],
                          "answer_type": r["answer_type"], "category": r["category"],
                          "source": "vqa_test", "history": [],
                          "unseen": r["category"] not in train_categories})

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "calib.jsonl", calib_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)
    for name, rows in [("calib_answers.json", calib_rows), ("test_answers.json", test_rows)]:
        with open(out_dir / name, "w", encoding="utf-8") as f:
            json.dump(_official_answers(rows), f, ensure_ascii=False, indent=1)
    class_counts = Counter(r["category"] for r in train_rows if r["category"])
    with open(out_dir / "class_counts.json", "w", encoding="utf-8") as f:
        json.dump(dict(sorted(class_counts.items())), f, indent=1)

    unseen = sorted({r["category"] for r in test_rows if r["unseen"]})
    stats.update({
        "train": len(train_rows), "train_vqa": len(train_rows) - n_instruct,
        "train_instruct": n_instruct, "calib": len(calib_rows), "test": len(test_rows),
        "test_unseen": sum(r["unseen"] for r in test_rows),
        "test_open": sum(r["answer_type"] == "OPEN" for r in test_rows),
        "test_closed": sum(r["answer_type"] == "CLOSED" for r in test_rows),
        "train_categories": len(train_categories), "unseen_categories": unseen,
    })
    stats["dropped_missing_image"] = dict(stats["dropped_missing_image"])
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    return stats
