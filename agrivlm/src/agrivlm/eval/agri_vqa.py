"""Scoring for Agri-LLaVA VQA-Bench — the benchmark behind the base paper's
closed-set accuracy (85.9) and open-set F1 (28.7).

``score_official`` reproduces Agri-LLaVA's ``agri_llava/eval/run_eval.py`` using its
vendored metric functions unchanged, so numbers are comparable with the paper.
``score_strict`` is the same except closed questions require the prediction's first
yes/no word to equal the ground truth (see the vendored NOTICE.md for why).

BLEU and the candidate-set "open accuracy" from run_eval.py are omitted: the base paper
reports neither, and they would add an nltk dependency.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from agrivlm.third_party.agri_llava_eval.evaluate_metrics import (
    calculate_exactmatch,
    calculate_f1score,
)
from agrivlm.third_party.agri_llava_eval.glossary import normalize_word

_YES_NO = re.compile(r"\b(yes|no)\b")


def load_answers(path: str | Path) -> list[dict]:
    """Ground truth: JSON list of {question_id, image, answer, answer_type}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_predictions(path: str | Path) -> list[dict]:
    """Predictions: JSONL, one {question_id, answer} per line."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_aligned(gt: Sequence[dict], pred: Sequence[dict]) -> None:
    gt_ids = [g["question_id"] for g in gt]
    pred_ids = [p["question_id"] for p in pred]
    if gt_ids != pred_ids:
        raise ValueError("predictions must match ground-truth question_ids in the same order")


def _items(gt: Sequence[dict], pred: Sequence[dict], strict: bool) -> list[dict]:
    _check_aligned(gt, pred)
    items = []
    for g, p in zip(gt, pred):
        gt_value = normalize_word(str(g["answer"]).lower())
        pred_value = normalize_word(str(p["answer"]).lower())
        kind = g["answer_type"]
        item = {"question_id": g["question_id"], "answer_type": kind}
        if kind == "OPEN":
            f1, precision, recall = calculate_f1score(pred_value, gt_value)
            item.update(score=float(f1), f1=float(f1), precision=float(precision),
                        recall=float(recall),
                        exact_match=float(calculate_exactmatch(pred_value, gt_value)))
        elif kind == "CLOSED":
            if strict:
                m = _YES_NO.search(pred_value)
                hit = int(m is not None and m.group(1) == gt_value)
            else:  # run_eval.py, verbatim logic
                hit = int(("yes" in pred_value or "no" in pred_value) and gt_value in pred_value)
            item.update(score=float(hit), hit=hit)
        else:
            raise ValueError(f"unknown answer_type {kind!r}")
        items.append(item)
    return items


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return 100.0 * sum(values) / len(values) if values else 0.0


def summarise(items: Sequence[dict]) -> dict[str, float]:
    open_items = [i for i in items if i["answer_type"] == "OPEN"]
    closed_items = [i for i in items if i["answer_type"] == "CLOSED"]
    return {
        "open_f1": _mean(i["f1"] for i in open_items),
        "open_precision": _mean(i["precision"] for i in open_items),
        "open_recall": _mean(i["recall"] for i in open_items),
        "open_exact_match": _mean(i["exact_match"] for i in open_items),
        "closed_accuracy": _mean(i["hit"] for i in closed_items),
        "n_open": float(len(open_items)),
        "n_closed": float(len(closed_items)),
    }


def score_official(gt: Sequence[dict], pred: Sequence[dict]) -> tuple[dict, list[dict]]:
    """(summary, per-item scores) under the benchmark's original protocol."""
    items = _items(gt, pred, strict=False)
    return summarise(items), items


def score_strict(gt: Sequence[dict], pred: Sequence[dict]) -> tuple[dict, list[dict]]:
    """Like :func:`score_official` but closed answers need a matching first yes/no word."""
    items = _items(gt, pred, strict=True)
    return summarise(items), items
