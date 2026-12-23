"""Extra context files for experiments A-D, from the verified rebuild in cache/conf.

A  ctx/train_fold<k>_raw.jsonl            five raw cases for every training turn (the evaluation files already exist)
B  ctx/{train,items,vqa}_..._names.jsonl  the CanDx list without the reference cases: photo and name only
C  ctx/train_fold<k>_var.jsonl            for every turn, N_LIB lists from random sub-libraries (see sub_library)
D  onlynew_fold<k>.json                   training turns of the new categories only
   replay_fold<k>_s<s>.json               the same plus as many turns of the known categories
"""
import argparse
import json
import random

import numpy as np

from common import CACHE, DATA, FOLDS, SEEDS, candidates_module, read_jsonl, write_jsonl, write_text

N_LIB = 4                 # lists per training turn (variable library)
KEEP_MIN = 0.3            # smallest share of the other categories that a sub-library keeps
LIB_SEED, REPLAY_SEED = 2027, 2028


# ---------------------------------------------------------------- pure helpers (unit-tested)
def names_only(rec: dict, cases_head: str, tail: str) -> dict:
    """A CanDx context record without its reference cases; renamed lines outside the list are dropped."""
    lines = rec["context"].split("\n")
    end = lines.index(cases_head)
    out = {**rec, "context": "\n".join(lines[:end] + [tail]), "retrieved": []}
    if "cct_lines" in rec:
        out["cct_lines"] = [i for i in rec["cct_lines"] if i < end]
    return out


def sub_library(categories: set[str], own: str, rng: random.Random) -> set[str]:
    """A random part of the training library. The turn's own category always stays, so only its competitors vary."""
    others = sorted(categories - {own})
    n = max(1, round(rng.uniform(KEEP_MIN, 1.0) * len(others)))
    return {own, *rng.sample(others, n)}


def replay_uids(new: list[str], old: list[str], seed: int) -> list[str]:
    """All new turns plus an equally large random sample of the old turns."""
    return sorted(new) + sorted(random.Random(seed).sample(sorted(old), min(len(new), len(old))))


def variable_rows(cand, memory, train: list[dict], known: set[str], tag: str) -> list[dict]:
    """N_LIB context records per turn, each from its own sub-library; reproducible for every turn."""
    rows = []
    for t in train:
        rng = random.Random(f"{LIB_SEED}/{tag}/{t['uid']}")
        alts = []
        for _ in range(N_LIB):
            rec = memory.candx(t["image_path"], t["question"], memory.mask(sub_library(known, t["category"], rng)))
            own = t["category"] in [c["category"] for c in rec["candidates"]]
            alts.append({"context": rec["context"], "candidates": rec["candidates"], "own_in_candidates": own,
                         "cct_lines": cand.own_lines(rec, t["category"]) if own else []})
        rows.append({"uid": t["uid"], "alts": alts})
    return rows


# ---------------------------------------------------------------- main
def load_memory(cand):
    from agrivlm.data import build_train_pairs, load_vqa_bench, val_images
    turns = build_train_pairs(DATA, ("vqa",))
    test = load_vqa_bench(DATA / "vqa/agri_llava_vqa_test_question.jsonl", DATA / "vqa/agri_llava_vqa_test_answer.json")
    image, clip, text = load_embeddings(CACHE / "emb_vqa.npz", CACHE / "text_emb.npz")
    memory = cand.Memory(turns, [str(DATA / "vqa/images" / r["image"]) for r in test], image, clip, text)
    return memory, turns, val_images(DATA)


def load_embeddings(photo_file, text_file) -> tuple[dict, dict, dict]:
    z, t = np.load(photo_file, allow_pickle=True), np.load(text_file, allow_pickle=True)
    paths = z["paths"].tolist()
    return (dict(zip(paths, z["dinov2_l_cls"].astype(np.float32))), dict(zip(paths, z["clip"].astype(np.float32))),
            {k: np.asarray(v, np.float32) for k, v in zip(t["texts"].tolist(), t["emb"])})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    cand = candidates_module()
    memory, turns, val = load_memory(cand)
    ctx = CACHE / "ctx"
    held = [set(json.loads((CACHE / f"heldout_fold{k}.json").read_text())) for k in FOLDS]
    stats = {}
    for k in map(int, a.folds.split(",")):
        usable = [t for t in turns if t["image"] not in val]
        train = [t for t in usable if t["category"] not in held[k]]
        known = {t["category"] for t in turns} - held[k]
        base = {r["uid"]: r for r in read_jsonl(ctx / f"train_fold{k}.jsonl")}
        if set(base) != {t["uid"] for t in train}:
            raise SystemExit(f"fold {k}: training turns differ from candidates.py")
        # A
        raw = memory.raw([dict(t) for t in train], "uid", memory.mask(known))
        write_jsonl(ctx / f"train_fold{k}_raw.jsonl",
                    [{key: r[key] for key in ("uid", "context", "retrieved")} for r in raw])
        # B
        files = [f"train_fold{k}"] + [f"{q}_fold{k}_{m}_candx" for q in ("items", "vqa") for m in ("seen", "photo1", "full")]
        for name in files:
            rows = [names_only(r, cand.CASES_HEAD, cand.TAIL) for r in read_jsonl(ctx / f"{name}.jsonl")]
            write_jsonl(ctx / f"{name.removesuffix('_candx')}_names.jsonl", rows)
        # C
        variable = variable_rows(cand, memory, train, known, f"vqa{k}")
        write_jsonl(ctx / f"train_fold{k}_var.jsonl", variable)
        # D
        new, old = [t["uid"] for t in usable if t["category"] in held[k]], [t["uid"] for t in train]
        write_text(CACHE / f"onlynew_fold{k}.json", json.dumps(sorted(new)))
        for s in SEEDS:
            write_text(CACHE / f"replay_fold{k}_s{s}.json", json.dumps(replay_uids(new, old, REPLAY_SEED + s)))
        alts = [x for r in variable for x in r["alts"]]
        stats[f"fold{k}"] = {
            "train_turns": len(train), "new_turns": len(new),
            "own_in_list_fixed": float(np.mean([r["own_in_candidates"] for r in base.values()])),
            "own_in_list_variable": float(np.mean([x["own_in_candidates"] for x in alts])),
            "distinct_lists_per_turn": float(np.mean([len({x["context"] for x in r["alts"]}) for r in variable]))}
        print(k, stats[f"fold{k}"], flush=True)
    write_text(CACHE / "context_stats.json", json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
