"""Readers for the Agri-LLaVA releases (CC-BY-NC-4.0) on the Hugging Face Hub.

* VQA-Bench test: ``agri_llava_vqa_test_question.jsonl`` + ``agri_llava_vqa_test_answer.json``
  joined on ``question_id``; ``answer_type`` is OPEN or CLOSED.
* VQA-Bench train and the instruction-tuning data: LLaVA-style JSON lists of
  ``{"image", "conversations": [{"from": "human"|"gpt", "value"}...]}``.

VQA-Bench image names encode the pest/disease category, e.g.
``apple_alternaria_leaf_spot_128.jpg`` -> ``apple_alternaria_leaf_spot``.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

_TRAILING_INDEX = re.compile(r"_\d+$")
_IMAGE_TOKEN = "<image>"


def category_from_image(name: str) -> str:
    stem = Path(name).stem
    return _TRAILING_INDEX.sub("", stem)


def answer_type_of(answer: str) -> str:
    """CLOSED for yes/no answers, OPEN otherwise (the train split has no answer_type)."""
    return "CLOSED" if answer.strip().lower().rstrip(".") in {"yes", "no"} else "OPEN"


def load_vqa_bench(questions_path: str | Path, answers_path: str | Path) -> list[dict]:
    """Test questions joined with answers, in question-file order. KeyError if any is missing."""
    with open(answers_path, encoding="utf-8") as f:
        answers = {a["question_id"]: a for a in json.load(f)}
    rows = []
    with open(questions_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            a = answers[q["question_id"]]
            if a["image"] != q["image"]:
                raise ValueError(f"image mismatch for question {q['question_id']}")
            rows.append({
                "question_id": q["question_id"], "image": q["image"], "question": q["question"],
                "answer": a["answer"], "answer_type": a["answer_type"],
                "category": category_from_image(q["image"]),
            })
    return rows


def load_conversations(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def _clean(text: str) -> str:
    return text.replace(_IMAGE_TOKEN, "").strip()


def iter_conversation_pairs(samples: Iterable[dict]) -> Iterator[dict]:
    """One dict per (human, gpt) turn: image, turn, question, answer, history (earlier turns)."""
    for idx, sample in enumerate(samples):
        conv = sample["conversations"]
        if len(conv) % 2:
            raise ValueError(f"sample {idx}: odd number of turns")
        history: list[tuple[str, str]] = []
        for t in range(0, len(conv), 2):
            h, g = conv[t], conv[t + 1]
            if h["from"] != "human" or g["from"] != "gpt":
                raise ValueError(f"sample {idx}: turn {t // 2} is not human->gpt")
            q, a = _clean(h["value"]), g["value"].strip()
            yield {"sample": idx, "image": sample["image"], "turn": t // 2, "question": q,
                   "answer": a, "history": list(history)}
            history.append((q, a))


def category_counts(items: Iterable[dict]) -> Counter:
    return Counter(i["category"] for i in items)


def split_by_categories(items: Sequence[dict], unseen: set[str]) -> tuple[list[dict], list[dict]]:
    seen_items = [i for i in items if i["category"] not in unseen]
    unseen_items = [i for i in items if i["category"] in unseen]
    return seen_items, unseen_items


def holdout_categories(categories: Iterable[str], fraction: float = 0.2, seed: int = 0) -> set[str]:
    """Deterministic random subset of categories to hold out of all training."""
    cats = sorted(set(categories))
    k = max(1, round(fraction * len(cats)))
    return set(random.Random(seed).sample(cats, k))


def vqa_image_subset(images: Iterable[str], fraction: float, seed: int = 0) -> set[str]:
    """Nested random subset of training images: the 10% subset is inside the 25% one, and so on."""
    imgs = sorted(set(images))
    random.Random(seed).shuffle(imgs)
    return set(imgs[: max(1, round(fraction * len(imgs)))])


VAL_FRACTION, VAL_SEED = 0.15, 1


def val_images(root: str | Path, fraction: float = VAL_FRACTION, seed: int = VAL_SEED) -> set[str]:
    """Fixed validation split: a random 15% of VQA-Bench *training* images (never test images)."""
    root = Path(root).expanduser()
    imgs = {p["image"] for p in iter_conversation_pairs(load_conversations(root / "vqa" / "agri_llava_vqa_train.json"))}
    return vqa_image_subset(imgs, fraction, seed)


def load_val_rows(root: str | Path) -> list[dict]:
    """Validation questions in the same format as :func:`load_vqa_bench` rows (for scoring)."""
    root = Path(root).expanduser()
    keep = val_images(root)
    rows = []
    for p in iter_conversation_pairs(load_conversations(root / "vqa" / "agri_llava_vqa_train.json")):
        if p["image"] in keep:
            rows.append({"question_id": len(rows), "image": p["image"], "question": p["question"],
                         "answer": p["answer"], "answer_type": answer_type_of(p["answer"]),
                         "category": category_from_image(p["image"])})
    return rows


def build_train_pairs(root: str | Path, sources: Sequence[str] = ("vqa", "instruct"),
                      exclude_categories: set[str] | None = None,
                      vqa_fraction: float = 1.0, exclude_val: bool = False) -> list[dict]:
    """Deterministic list of training (question, answer) turns with a stable ``uid``.

    ``vqa``: VQA-Bench train (category from the image name, answer_type inferred).
    ``instruct``: instruction-tuning conversations (multi-turn; category ``"instruct"``).
    ``exclude_categories`` drops VQA pairs of held-out categories (E4b); ``vqa_fraction`` keeps the
    VQA pairs of a nested random subset of training images (E7 low-data study).
    """
    root = Path(root).expanduser()
    pairs: list[dict] = []
    if "vqa" in sources:
        vqa = list(iter_conversation_pairs(load_conversations(root / "vqa" / "agri_llava_vqa_train.json")))
        keep = vqa_image_subset((p["image"] for p in vqa), vqa_fraction) if vqa_fraction < 1.0 else None
        held_val = val_images(root) if exclude_val else set()
        for p in vqa:
            if p["image"] in held_val:
                continue
            p["category"] = category_from_image(p["image"])
            if exclude_categories and p["category"] in exclude_categories:
                continue
            if keep is not None and p["image"] not in keep:
                continue
            p.update(uid=f"vqa:{p['sample']}:{p['turn']}", answer_type=answer_type_of(p["answer"]),
                     image_path=str(root / "vqa" / "images" / p["image"]), short_answer=True)
            pairs.append(p)
    if "instruct" in sources:
        for p in iter_conversation_pairs(load_conversations(root / "instruct" / "agri_llava_instruction_tuning.json")):
            p.update(uid=f"inst:{p['sample']}:{p['turn']}", category="instruct", answer_type="OPEN",
                     image_path=str(root / "instruct" / "images" / p["image"]), short_answer=False)
            pairs.append(p)
    return pairs


def student_sample_pairs(pairs: Sequence[dict], samples_path: str | Path) -> list[dict]:
    """Training turns whose target is the student's own sampled answer (on-policy KD).

    Each keeps its source turn's image / question / history, gets uid ``gen:<uid>`` and
    ``ce=False`` (no cross-entropy: the sample is not ground truth, only the teacher's
    distribution on it is learned). Empty samples are dropped.
    """
    by_uid = {p["uid"]: p for p in pairs}
    out = []
    with open(Path(samples_path).expanduser(), encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["uid"] in by_uid and s["answer"].strip():
                out.append({**by_uid[s["uid"]], "uid": f"gen:{s['uid']}", "answer": s["answer"], "ce": False})
    return out
