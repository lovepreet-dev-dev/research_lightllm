"""Experiment F (transfer paper): is the AgMMU loss after fine-tuning a loss of ability or of answer format?

One model, every condition, one output file. Conditions = image x readout x option order:
  image    aligned (the question's photos), none, mismatched (photos of another inquiry, see donors)
  letter   P(letter) of the next token, options shown, all four cyclic option orders (as scripts/eval_agmmu.py)
  text     mean log-probability of each option as the answer to the open question, options NOT shown, plus the same
           score after a neutral prompt without photo or question (prior), for a prior-corrected sensitivity analysis

  python ../conference_paper/experiments/readout.py --model OpenGVLab/InternVL3-1B-hf --out outputs/conf_f/base.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from common import group, write_jsonl, write_text

LETTERS, DONOR_SEED = "ABCD", 2029
PRIOR_PROMPT = "Answer a question about a plant."


# ---------------------------------------------------------------- pure helpers (unit-tested)
def rotate(options: list[str], shift: int) -> list[str]:
    return options[shift:] + options[:shift]


def unrotate(position: int, shift: int, n: int = 4) -> int:
    """Index in the original option list of the option shown at ``position`` after ``rotate(options, shift)``."""
    return (position + shift) % n


def donors(rows: list[dict], seed: int = DONOR_SEED) -> dict[int, int]:
    """For every question another question whose photos replace its own: never the same inquiry; the same number of
    photos and the same question type when possible, then the same number, then any."""
    rng, out = random.Random(seed), {}
    for r in rows:
        others = [d for d in rows if d["faq_id"] != r["faq_id"] and set(d["images"]).isdisjoint(r["images"])]
        same = [d for d in others if len(d["images"]) == len(r["images"])]
        typed = [d for d in same if d["qtype"] == r["qtype"]]
        pool = typed or same or others
        if not pool:
            raise ValueError(f"no donor for question {r['question_id']}")
        out[r["question_id"]] = rng.choice(pool)["question_id"]
    return out


def letter_prompt(row: dict, options: list[str]) -> str:
    listed = "\n".join(f"{a}. {o}" for a, o in zip(LETTERS, options))
    return f"{row['question'].strip()}\n{listed}\nAnswer with the option's letter from the given choices directly."


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def text_scores(vlm, prompts: list[str], images: list[list], answers: list[str]) -> list[float]:
    """Mean log-probability of the answer tokens (end token included) after each prompt with its photos."""
    from agrivlm.train_core import answer_logits, per_row_mean
    from agrivlm.vlm import IGNORE_INDEX, _encode, answer_ids
    tok, texts, targets = vlm.tokenizer, [], []
    for prompt, ims, answer in zip(prompts, images, answers):
        content = [{"type": "image"} for _ in ims] + [{"type": "text", "text": prompt}]
        head = vlm.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                 add_generation_prompt=True)
        targets.append(answer_ids(vlm, answer))
        texts.append(head + tok.decode(targets[-1]))
    if any(images):
        enc = _encode(vlm, texts, images, padding_side="right")
    else:
        old, tok.padding_side = tok.padding_side, "right"
        try:
            enc = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        finally:
            tok.padding_side = old
    labels = torch.full_like(enc["input_ids"], IGNORE_INDEX)
    for b, ids in enumerate(targets):
        end = int(enc["attention_mask"][b].nonzero()[-1]) + 1
        if enc["input_ids"][b, end - len(ids):end].tolist() != ids:
            raise ValueError(f"answer tokenisation mismatch: {answers[b]!r}")
        labels[b, end - len(ids):end] = torch.tensor(ids)
    enc["labels"] = labels
    enc = enc.to(vlm.device)
    logits, target, row = answer_logits(vlm.model, enc)
    logp = torch.log_softmax(logits.float(), -1).gather(-1, target[:, None]).squeeze(-1)
    return per_row_mean(logp, row, len(prompts)).tolist()


def load_rows(root: str, max_images: int) -> list[dict]:
    """The 771 questions of scripts/eval_agmmu.py: at least one readable photo, at most ``max_images``."""
    from PIL import Image, ImageFile

    from agrivlm.data import load_agmmu_mcq
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    def readable(path) -> bool:
        try:
            with Image.open(path) as im:
                im.convert("RGB").load()
            return True
        except Exception:  # noqa: BLE001 -- unreadable files are skipped, as in eval_agmmu.py
            return False

    rows = []
    for r in load_agmmu_mcq(root):
        r["images"] = [str(p) for p in r["images"] if readable(p)][:max_images]
        if r["images"]:
            rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="~/data/agmmu")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, help="first N questions (smoke test)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and out.stat().st_size:
        print(f"skip {out} (done)")
        return
    from agrivlm.vlm import claim_gpu, load_image, load_vlm, mcq_letter_probs
    claim_gpu()
    rows = load_rows(a.data, 3)
    donor = donors(rows)                                  # over all questions, also in a smoke test
    photos = {r["question_id"]: r["images"] for r in rows}
    rows = rows[: a.limit] if a.limit else rows
    vlm = load_vlm(a.model, max_patches=2)
    t0, records = time.time(), []
    for i in range(0, len(rows), a.batch_size):
        batch = rows[i:i + a.batch_size]
        sets = {"aligned": [[load_image(p) for p in r["images"]] for r in batch], "none": [[] for _ in batch],
                "mismatched": [[load_image(p) for p in photos[donor[r["question_id"]]]] for r in batch]}
        res = [{"question_id": r["question_id"], "faq_id": r["faq_id"], "qtype": r["qtype"], "n_images": len(r["images"]),
                "gold": LETTERS.index(r["answer"]), "donor": donor[r["question_id"]], "letter": {}, "text": {}} for r in batch]
        for name, images in sets.items():
            for shift in range(4):
                probs = mcq_letter_probs(vlm, [letter_prompt(r, rotate(r["options"], shift)) for r in batch], images)
                for x, p in zip(res, probs.tolist()):
                    x["letter"].setdefault(name, []).append([round(p[(j - shift) % 4], 6) for j in range(4)])
        for x, r, *ims in zip(res, batch, *sets.values()):
            for name, images in zip(sets, ims):
                x["text"][name] = [round(v, 5) for v in text_scores(vlm, [r["question"].strip()] * 4, [images] * 4, r["options"])]
            x["prior"] = [round(v, 5) for v in text_scores(vlm, [PRIOR_PROMPT] * 4, [[]] * 4, r["options"])]
        records += res
        if (i // a.batch_size) % 25 == 0:
            print(f"{len(records)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    write_jsonl(out, records)
    write_text(Path(str(out) + ".meta.json"), json.dumps(
        {"model": a.model, "n": len(records), "inquiries": len(group(records, "faq_id")), "seconds": time.time() - t0,
         "device": torch.cuda.get_device_name(0)}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
