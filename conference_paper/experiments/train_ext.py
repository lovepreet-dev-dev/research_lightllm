"""agrivlm/scripts/train.py with three extra options; the training loop itself is reused unchanged.

  --pairs FILE          read the training turns from a JSONL file instead of VQA-Bench (experiment E)
  --only-uids FILE      keep only these turns (JSON list; experiment D)
  --alt-contexts FILE   several contexts per turn; one is drawn at random at every use (experiment C). Needs --rag-train
                        with the ordinary contexts of the same turns, because train.py reads those first.

Run from ~/agrivlm: python ../conference_paper/experiments/train_ext.py ...   All other options go to train.py.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

NEEDED = ("uid", "image", "image_path", "question", "answer", "category", "answer_type", "short_answer")


def read_rows(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def turn_with_context(item: dict, alt: dict, names: list[str], p_rename: float, rng) -> dict:
    """One use of a turn: its question behind the drawn context, renamed with probability p_rename if eligible."""
    from agrivlm.cct import candx_names, cct_prompt, pseudo_name
    if p_rename and alt["own_in_candidates"] and rng.random() < p_rename:
        known = candx_names(names, alt["candidates"], item["category"])
        prompt, answer = cct_prompt(item["q0"], item["answer"], alt["context"], alt["cct_lines"], known, pseudo_name(rng))
        return {**item, "question": prompt, "answer": answer}
    return {**item, "question": f"{alt['context']}\n{item['q0']}"}


class VariablePairs:
    """Dataset with the same output as train.Pairs, drawing one of the turn's contexts at every use."""

    def __init__(self, pairs: list[dict], cct: float, alts: dict[str, list[dict]]):
        from agrivlm.cct import category_names
        missing = [p["uid"] for p in pairs if not alts.get(p["uid"])]
        if missing:
            raise SystemExit(f"{len(missing)} training turns have no alternative contexts, e.g. {missing[:3]}")
        self.pairs, self.cct, self.alts = pairs, cct, alts
        self.names = category_names([{**p, "question": p["q0"]} for p in pairs])

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        from agrivlm.vlm import load_image
        item = self.pairs[i]
        alt = random.choice(self.alts[item["uid"]])
        turn = turn_with_context(item, alt, self.names.get(item["category"], []), self.cct, random)
        return turn, load_image(item["image_path"])


def select_pairs(pairs: list[dict], only: str | None) -> list[dict]:
    """Keep the requested turns and remember every original question under q0."""
    if only:
        keep = set(json.loads(Path(only).read_text()))
        missing = keep - {p["uid"] for p in pairs}
        if missing:
            raise SystemExit(f"{len(missing)} requested turns do not exist, e.g. {sorted(missing)[:3]}")
        pairs = [p for p in pairs if p["uid"] in keep]
    return [{"history": [], **p, "q0": p["question"]} for p in pairs]


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--pairs")
    ap.add_argument("--only-uids")
    ap.add_argument("--alt-contexts")
    ext, rest = ap.parse_known_args()
    if ext.alt_contexts and "--rag-train" not in rest:
        raise SystemExit("--alt-contexts needs --rag-train")
    sys.argv = ["train.py", *rest]
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import agrivlm.data
    import train
    original = agrivlm.data.build_train_pairs

    def build_train_pairs(root, sources, exclude=None, fraction=1.0, exclude_val=False):
        if ext.pairs:
            pairs = read_rows(ext.pairs)
            bad = [p.get("uid") for p in pairs if any(k not in p for k in NEEDED)]
            if bad:
                raise SystemExit(f"{len(bad)} rows of {ext.pairs} lack a field, e.g. {bad[:3]}")
            pairs = [p for p in pairs if not exclude or p["category"] not in exclude]
        else:
            pairs = original(root, sources, exclude, fraction, exclude_val)
        pairs = select_pairs(pairs, ext.only_uids)
        print(f"train_ext: {len(pairs)} turns", flush=True)
        return pairs

    agrivlm.data.build_train_pairs = build_train_pairs          # train.main() imports it from the package when it runs
    if ext.alt_contexts:
        alts = {r["uid"]: r["alts"] for r in read_rows(ext.alt_contexts)}
        train.Pairs = lambda pairs, cct=0.0: VariablePairs(pairs, cct, alts)
    train.main()


if __name__ == "__main__":
    main()
