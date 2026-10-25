"""AgMMU evaluation set (Gauba et al., arXiv:2504.10568): multiple-choice questions distilled from real
grower <-> Cooperative-Extension-expert dialogues. Used for zero-shot cross-benchmark transfer."""
from __future__ import annotations

import json
from pathlib import Path

LETTERS = "ABCD"


def load_agmmu_mcq(root: str | Path, eval_file: str = "agmmu_e_filtered_hf1.json") -> list[dict]:
    """Rows with question_id, faq_id, qtype, image paths, background, question, options, answer letter.

    Questions without four options, or whose images are all missing on disk, are skipped; callers
    can compare ``len(rows)`` with the number of entries in the file.
    """
    root = Path(root).expanduser()
    raw = json.loads((root / eval_file).read_text())
    rows = []
    for q in raw:
        opts = q.get("options") or []
        if len(opts) != 4 or q["answer"] not in opts:
            continue
        imgs = []
        for p in q["images"]:
            rel = p.lstrip("./")  # "images/<id>/<file>"; the HF archive stores it as "copied_images/<id>/<file>"
            hit = next((c for c in (root / rel, root / ("copied_" + rel)) if c.exists() and c.stat().st_size > 0), None)
            if hit is not None:
                imgs.append(hit)
        if not imgs:
            continue
        rows.append({"question_id": len(rows), "faq_id": q["faq-id"], "qtype": q["qtype"], "images": imgs,
                     "background": q.get("question_background", ""), "question": q["question"],
                     "options": opts, "answer": LETTERS[opts.index(q["answer"])]})
    return rows


def mcq_prompt(row: dict) -> str:
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, row["options"]))
    return (f"{row['background'].strip()}\n{row['question'].strip()}\n{opts}\n"
            "Answer with the option's letter from the given choices directly.")
