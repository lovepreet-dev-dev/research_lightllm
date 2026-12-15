"""Plan 14: rebuild the data-only part of cache/f14 after the HPC cache folder was emptied (2026-12-14 ~10:40).

Writes names.json, heldout_fold<k>.json and items_<setting>.jsonl exactly as candidates.py does (same code paths, no
image or text embeddings needed) and checks them against what survived: outputs/f14/folds.json and the item ids,
roles and categories recorded in the prediction files. The context files (cache/f14/ctx) need the DINOv2/CLIP
embeddings and are NOT rebuilt; analyses that need them (memory top-1, recall, conformal pools) keep the values of
the pre-registered run (outputs/f14, seed 0), which do not depend on the training seed.

  python future/14_candx/rebuild_items.py [--check-only]
"""
import argparse
import collections
import json
from pathlib import Path

import candidates as cd  # same directory (python puts the script's folder on sys.path)

CACHE, OUT = Path("cache/f14"), Path("outputs/f14")


def build(root=cd.ROOT):
    from agrivlm.cct import category_names
    from agrivlm.data import build_train_pairs, load_vqa_bench, val_images
    turns = build_train_pairs(root, ("vqa",))
    test = load_vqa_bench(root / "vqa/agri_llava_vqa_test_question.jsonl", root / "vqa/agri_llava_vqa_test_answer.json")
    for r in test:
        r["image_path"] = str(root / "vqa/images" / r["image"])
    val = val_images(root)
    train_imgs = {t["image"]: t for t in turns}
    test_imgs = {r["image"]: r for r in test}
    cats_all = sorted({t["category"] for t in turns} | {r["category"] for r in test})
    gold = category_names([*turns, *test])
    gold = {c: gold.get(c) or [cd.category_words(c)] for c in cats_all}
    # canonical name: as Memory.__init__ + main() of candidates.py (identification answers of the category's train photos)
    idc = collections.defaultdict(collections.Counter)
    for t in turns:
        a = cd.id_short_answer(t["question"], t["answer"])
        if a:
            idc[t["image_path"]][a] += 1
    by_cat = collections.defaultdict(list)
    for p in sorted({t["image_path"] for t in turns}):
        from agrivlm.data import category_from_image
        by_cat[category_from_image(Path(p).name)].append(p)
    canon = {}
    for c in cats_all:
        cnt = collections.Counter()
        for p in by_cat.get(c, []):
            cnt.update(idc.get(p, {}))
        canon[c] = cd.most_common_name(cnt, c)
    folds = cd.make_folds(cats_all)
    items = {}
    for setting in ["full"] + [f"fold{k}" for k in range(cd.N_FOLDS)]:
        held = set() if setting == "full" else set(folds[int(setting[4:])])
        rows = []
        if setting == "full":
            rows += [(im, r, "test", "seen") for im, r in sorted(test_imgs.items())]
            rows += [(im, t, "train", "cal") for im, t in sorted(train_imgs.items()) if im in val]
        else:
            rows += [(im, r, "test", "novel" if r["category"] in held else "seen") for im, r in sorted(test_imgs.items())]
            for im, t in sorted(train_imgs.items()):
                if t["category"] in held:
                    rows.append((im, t, "train", "novel"))
                elif im in val:
                    rows.append((im, t, "train", "cal"))
        items[setting] = [{"item_id": im, "image": im, "image_path": r["image_path"], "category": r["category"],
                           "split": sp, "role": role, "question": cd.CANON_Q} for im, r, sp, role in rows]
    return {"gold": gold, "canonical": canon}, folds, items


def check(folds, items) -> list[str]:
    errs = []
    saved = json.loads((OUT / "folds.json").read_text())["folds"]
    if saved != folds:
        errs.append("folds differ from outputs/f14/folds.json")
    for s, rows in items.items():
        want = {r["item_id"]: (r["role"], r["category"]) for r in rows}
        pred = OUT / s / ("sft_s0_items_none.jsonl" if s != "full" else "sft_s0_items_none.jsonl")
        if not pred.exists():
            errs.append(f"{pred} missing")
            continue
        got = {}
        for line in pred.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                got[r["item_id"]] = (r.get("role"), r.get("category"))
        if set(got) != set(want):
            errs.append(f"{s}: item ids differ ({len(got)} predicted vs {len(want)} rebuilt)")
        bad = [i for i in got if i in want and got[i] != want[i]]
        if bad:
            errs.append(f"{s}: {len(bad)} items with a different role/category, e.g. {bad[:2]}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    names, folds, items = build()
    errs = check(folds, items)
    for s, rows in items.items():
        c = collections.Counter(r["role"] for r in rows)
        print(f"{s}: {len(rows)} items {dict(c)}")
    if errs:
        raise SystemExit("rebuild does not match the surviving outputs:\n  " + "\n  ".join(errs))
    print("rebuilt folds and items match outputs/f14 (folds.json and the prediction files)")
    if a.check_only:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "names.json").write_text(json.dumps(names, indent=1, ensure_ascii=False))
    for k, f in enumerate(folds):
        (CACHE / f"heldout_fold{k}.json").write_text(json.dumps(f))
    for s, rows in items.items():
        cd.dump(CACHE / f"items_{s}.jsonl", rows)
    print(f"wrote {CACHE}/names.json, heldout_fold0-4.json, items_*.jsonl (context files not rebuilt)")


if __name__ == "__main__":
    main()
