"""Experiment E: does the gain on new diseases and the loss on known ones repeat on PlantWild? (naming only)

  python plantwild.py select     choose and extract photos -> cache/conf_pw/{photos/,turns.jsonl,items.jsonl,...}
  python plantwild.py contexts   folds, libraries and prompts (after embed_photos.py plantwild)

Only photos of the OFFICIAL TRAIN partition are used. The official validation and test photos stay reserved for the
journal protocol (journal_memory_updates/PROTOCOL.md). One photo per duplicate group is available (records.json of the
journal preparation). Healthy classes ("<crop> leaf") are always known; the disease classes are split into five folds.
"""
from __future__ import annotations

import io
import json
import random
import re
import sys
import zipfile
from pathlib import Path

from build_contexts import load_embeddings, variable_rows
from common import AGRI, FOLDS, candidates_module, group, read_jsonl, write_jsonl, write_text

SOURCE = Path("~/journal_memory_updates/private").expanduser()
CACHE = AGRI / "cache/conf_pw"
N_LIBRARY, N_QUERY, FEW = 20, 10, 5      # photos per class: stored and used for training / asked / "five photos" state
SEED, MAX_SIDE = 2027, 896               # the student sees at most four 448-pixel tiles
QUESTIONS = ("What is the name of the pest or disease in the picture?",       # first = the question asked at test time
             "What disease or pest can be seen on this plant?",
             "What is the name of the problem on this plant?",
             "What disease does this plant have?")


# ---------------------------------------------------------------- pure helpers (unit-tested)
def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def is_healthy(label: str, host: str) -> bool:
    return label.lower() == f"{host} leaf".lower()


def answer_of(label: str, host: str) -> str:
    return f"healthy {label}" if is_healthy(label, host) else label


def choose(files: list[str], label: str) -> tuple[list[str], list[str]]:
    """(library photos, query photos) of one class; small classes keep at most a third for queries."""
    files = sorted(files)
    random.Random(f"{SEED}/{label}").shuffle(files)
    n = min(N_QUERY, len(files) // 3)
    return files[n:n + N_LIBRARY], files[:n]


# ---------------------------------------------------------------- step 1
def select() -> None:
    from PIL import Image, ImageOps
    records = [r for r in json.loads((SOURCE / "plantwild/records.json").read_text())
               if r["split"] == "train" and r.get("keep")]
    if len({r["group"] for r in records}) != len(records):
        raise SystemExit("more than one photo of a duplicate group")
    classes, turns, items = {}, [], []
    (CACHE / "photos").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE / "data/plantwild.zip") as archive:
        for label, rows in sorted(group(records, "label").items()):
            host, cat = rows[0]["host"], slug(label)
            if cat in classes or re.search(r"_\d+$", cat):
                raise SystemExit(f"class name {label!r} cannot be used as a file name")
            answer = answer_of(label, host)
            library, queries = choose([r["file"] for r in rows], label)
            classes[cat] = {"label": label, "host": host, "healthy": is_healthy(label, host), "answer": answer,
                            "library": len(library), "queries": len(queries)}
            for i, file in enumerate([*library, *queries]):
                name = f"{cat}_{i}.jpg"
                path = CACHE / "photos" / name
                if not path.exists():
                    with Image.open(io.BytesIO(archive.read(file))) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((MAX_SIDE, MAX_SIDE))
                        im.save(path, quality=95)
                row = {"image": name, "image_path": str(path), "category": cat, "source": file}
                if i < len(library):
                    turns.append({**row, "uid": f"pw:{cat}:{i}", "question": QUESTIONS[i % len(QUESTIONS)],
                                  "answer": answer, "answer_type": "OPEN", "short_answer": True, "history": []})
                else:
                    items.append({**row, "item_id": name, "question": QUESTIONS[0]})
    write_jsonl(CACHE / "turns.jsonl", turns)
    write_jsonl(CACHE / "items.jsonl", items)
    write_text(CACHE / "classes.json", json.dumps(classes, indent=1))
    sick = sum(not c["healthy"] for c in classes.values())
    print(f"{len(classes)} classes ({sick} diseases), {len(turns)} library photos, {len(items)} query photos")


# ---------------------------------------------------------------- step 2
def contexts() -> None:
    cand = candidates_module()
    if QUESTIONS[0] != cand.CANON_Q or any(not cand.id_short_answer(q, "x y") for q in QUESTIONS):
        raise SystemExit("a question is not recognised as an identification question")
    turns, items = read_jsonl(CACHE / "turns.jsonl"), read_jsonl(CACHE / "items.jsonl")
    classes = json.loads((CACHE / "classes.json").read_text())
    unnamed = [c for c, v in classes.items() if cand.id_short_answer(QUESTIONS[0], v["answer"]) is None]
    if unnamed:
        raise SystemExit(f"no usable name for {unnamed}")
    memory = cand.Memory(turns, [r["image_path"] for r in items], *load_embeddings(CACHE / "emb.npz", CACHE / "text_emb.npz"))
    folds = cand.make_folds([c for c, v in classes.items() if not v["healthy"]], seed=SEED)
    ctx, stats = CACHE / "ctx", {}
    for k in FOLDS:
        held = set(folds[k])
        known = set(classes) - held
        write_text(CACHE / f"heldout_fold{k}.json", json.dumps(sorted(held)))
        write_jsonl(CACHE / f"items_fold{k}.jsonl",
                    [{**r, "role": "novel" if r["category"] in held else "seen"} for r in items])
        few = [p for c in sorted(held) for p in memory.train_by_cat[c][:FEW]]
        states = {"seen": memory.mask(known), "five": memory.mask(known, few), "full": memory.mask(None)}
        for state, mask in states.items():
            rows = [{"item_id": r["item_id"], **cand.public(memory.candx(r["image_path"], r["question"], mask))} for r in items]
            write_jsonl(ctx / f"items_fold{k}_{state}_candx.jsonl", rows)
            top = [x["candidates"][0]["category"] == r["category"] for r, x in zip(items, rows)]
            five = [r["category"] in [c["category"] for c in x["candidates"]] for r, x in zip(items, rows)]
            for role in ("novel", "seen"):
                pick = [i for i, r in enumerate(items) if (r["category"] in held) == (role == "novel")]
                stats[f"fold{k}/{state}/{role}"] = {"n": len(pick), "top1": sum(top[i] for i in pick) / len(pick),
                                                    "top5": sum(five[i] for i in pick) / len(pick)}
            if state != "five":
                write_jsonl(ctx / f"items_fold{k}_{state}_raw.jsonl", memory.raw([dict(r) for r in items], "item_id", mask))
        train = [t for t in turns if t["category"] in known]
        rows = []
        for t in train:
            rec = memory.candx(t["image_path"], t["question"], states["seen"])
            own = t["category"] in [c["category"] for c in rec["candidates"]]
            rows.append({"uid": t["uid"], **cand.public(rec), "own_in_candidates": own,
                         "cct_lines": cand.own_lines(rec, t["category"]) if own else []})
        write_jsonl(ctx / f"train_fold{k}.jsonl", rows)
        write_jsonl(ctx / f"train_fold{k}_raw.jsonl", memory.raw([dict(t) for t in train], "uid", states["seen"]))
        write_jsonl(ctx / f"train_fold{k}_var.jsonl", variable_rows(cand, memory, train, known, f"pw{k}"))
        print(k, len(train), "training turns", {s: stats[f"fold{k}/full/{s}"] for s in ("novel", "seen")}, flush=True)
    write_text(CACHE / "context_stats.json", json.dumps({"folds": folds, "stats": stats}, indent=1))


if __name__ == "__main__":
    steps = {"select": select, "contexts": contexts}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
