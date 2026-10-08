"""Readers for the Agri-LLaVA datasets (CC-BY-NC-4.0, https://huggingface.co/Agri-LLaVA-Anonymous).

Raw formats, as published:

* VQA-Bench train  ``agri_llava_vqa_train.json``: LLaVA conversations, one Q/A turn each,
  images named ``<crop>_<disease or pest>_<n>.jpg``.
* VQA-Bench test   ``agri_llava_vqa_test_question.jsonl`` ({question_id, image, question})
  + ``agri_llava_vqa_test_answer.json`` ({question_id, image, answer, answer_type}).
* Instruction data ``agri_llava_instruction_tuning.json``: multi-turn LLaVA conversations,
  images named ``image<n>.jpg`` (so they carry no category).

The category of a VQA image is its file name without the trailing ``_<n>``; the
benchmark leaves some categories out of training, which is how "unseen" diseases are
defined here (a test category absent from the training split).
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

_TRAILING_INDEX = re.compile(r"_\d+$")
_IMAGE_TOKEN = re.compile(r"\s*<image>\s*")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def category_from_image(name: str) -> str:
    """``apple_alternaria_leaf_spot_128.jpg`` -> ``apple_alternaria_leaf_spot``."""
    stem = Path(name).stem
    return _TRAILING_INDEX.sub("", stem)


def infer_answer_type(answer: str) -> str:
    """VQA-Bench convention: yes/no answers are CLOSED, everything else OPEN."""
    return "CLOSED" if str(answer).strip().strip(".!").lower() in {"yes", "no"} else "OPEN"


def read_json(path: str | Path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Mapping]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_vqa_bench(questions_path: str | Path, answers_path: str | Path) -> list[dict]:
    """Join the test questions and answers on question_id (answers file order).

    Raises KeyError if an answer has no matching question.
    """
    questions = {q["question_id"]: q for q in read_jsonl(questions_path)}
    rows = []
    for a in read_json(answers_path):
        q = questions[a["question_id"]]
        if q["image"] != a["image"]:
            raise ValueError(f"image mismatch for question_id {a['question_id']}")
        rows.append({
            "question_id": a["question_id"],
            "image": a["image"],
            "question": q["question"],
            "answer": a["answer"],
            "answer_type": a["answer_type"],
            "category": category_from_image(a["image"]),
        })
    return rows


def _clean_question(text: str) -> str:
    return _IMAGE_TOKEN.sub(" ", text).strip()


def iter_conversation_pairs(samples: Iterable[Mapping], max_history: int | None = None
                            ) -> Iterator[dict]:
    """Flatten LLaVA conversations into (question, answer) pairs, one per gpt turn.

    Each pair keeps the earlier turns of its conversation as ``history`` (at most
    ``max_history`` most recent pairs; None keeps all). The ``<image>`` placeholder is
    removed: the model wrappers insert the image themselves.
    """
    for sample in samples:
        conv = sample["conversations"]
        if len(conv) % 2:
            raise ValueError(f"odd number of turns for image {sample.get('image')}")
        history: list[list[str]] = []
        for turn, i in enumerate(range(0, len(conv), 2)):
            human, gpt = conv[i], conv[i + 1]
            if human.get("from") != "human" or gpt.get("from") != "gpt":
                raise ValueError(f"expected human/gpt alternation for image {sample.get('image')}")
            question, answer = _clean_question(human["value"]), gpt["value"].strip()
            kept = history if max_history is None else history[-max_history:] if max_history else []
            yield {"image": sample["image"], "question": question, "answer": answer,
                   "turn": turn, "history": [list(h) for h in kept]}
            history.append([question, answer])


def split_by_categories(items: Sequence[Mapping], unseen: set[str]) -> tuple[list, list]:
    """(items whose category is not in ``unseen``, items whose category is)."""
    seen_items = [i for i in items if i["category"] not in unseen]
    unseen_items = [i for i in items if i["category"] in unseen]
    return seen_items, unseen_items


def category_counts(items: Iterable[Mapping]) -> Counter:
    return Counter(i["category"] for i in items)


def build_image_index(root: str | Path) -> dict[str, str]:
    """Map image file name -> path, searching ``root`` recursively.

    The archives extract into nested folders whose layout is not documented, so images
    are found by file name. If a name occurs more than once, the first path (in sorted
    walk order) is kept and a warning reports how many names were duplicated.
    """
    index: dict[str, str] = {}
    duplicates = 0
    for dirpath, dirnames, files in os.walk(root):
        dirnames.sort()
        for name in sorted(files):
            if name.lower().endswith(IMAGE_SUFFIXES):
                if name in index:
                    duplicates += 1
                    continue
                index[name] = os.path.join(dirpath, name)
    if duplicates:
        print(f"warning: {duplicates} duplicate image names under {root}; kept the first of each")
    return index
