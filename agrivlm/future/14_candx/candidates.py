"""Plan 14 (CanDx), step 1: folds, names, evaluation items and every context file (README "File contracts").

Case memory = labelled VQA-Bench *train* photos (validation images included), embedded by frozen DINOv2-L (CLS,
``cache/f13/emb_vqa.npz``). For every query the query photo itself and its near-duplicates (CLIP cosine >= 0.95)
are removed from the memory. Two context kinds per query and memory:

  raw    plan-13 format, unchanged: the 5 nearest photos' closest-question turns (``memory_retrieve.retrieve``)
  candx  the K = 5 categories ranked by their best photo's cosine to the query, with their canonical name and
         similarity, then the 3 nearest photos' closest-question turns as reference cases (answers cut to 30 words)

Canonical name of a category = the most frequent short answer to its identification questions among the memory's
turns (after the query's own photo and its near-duplicates are removed; ties by name), else the category id as words.

Settings: ``full`` (memory ``all`` = all train photos) and ``fold0..fold4`` (new 5-fold split of the categories,
seed 2026; memories ``seen``, ``photo1``, ``full``). Training contexts (candx and, for ``full``, raw for RAFT):
every non-validation VQA train turn of the setting's training categories, memory = train photos of those
categories (validation photos included), leave-one-out.

  python future/14_candx/candidates.py --settings full,fold0,fold1,fold2,fold3,fold4
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path("~/data/agri_llava").expanduser()
CANON_Q = "What is the name of the pest or disease in the picture?"
K_CAND, K_CASES, K_RAW = 5, 3, 5
CASE_WORDS = 30
FOLD_SEED, N_FOLDS = 2026, 5
NEAR_DUP = 0.95
HEAD = "Possible diagnoses from similar reference photos (use them only if they match the image):"
CASES_HEAD = "Reference cases:"
TAIL = "Now answer the question about the new image."
_spec = importlib.util.spec_from_file_location(
    "mr13", Path(__file__).resolve().parents[1] / "13_monitor" / "memory_retrieve.py")
mr13 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mr13)   # noqa: E702
assert mr13.NEAR_DUP == NEAR_DUP


# ---------------------------------------------------------------- pure helpers (unit-tested)
def id_short_answer(question: str, answer: str) -> str | None:
    """The short answer of an identification question (the CCT / explore_dx rule), else None."""
    from agrivlm.cct import ID_RE
    a = answer.strip().rstrip(".")
    if ID_RE.search(question) and 0 < len(a.split()) <= 6 and a.lower() not in {"yes", "no"}:
        return a
    return None


def category_words(c: str) -> str:
    return c.replace("_", " ").strip()


def make_folds(categories, seed: int = FOLD_SEED, n: int = N_FOLDS) -> list[list[str]]:
    cats = sorted(set(categories))
    random.Random(seed).shuffle(cats)
    return [sorted(cats[i::n]) for i in range(n)]


def most_common_name(counter: collections.Counter, category: str) -> str:
    if not counter:
        return category_words(category)
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def rank_photos(qi: int, mask: np.ndarray, S: np.ndarray, ND: np.ndarray) -> list[tuple[int, float]]:
    """Memory photos (indices into the sorted photo list) by descending DINOv2 cosine to photo ``qi``; the query and
    its near-duplicates are removed. Ties keep the sorted-path order (as ``memory_retrieve.retrieve``)."""
    m = mask.copy()
    if qi < len(m):
        m[qi] = False
    m &= ~ND[qi]
    idx = np.nonzero(m)[0]
    sims = S[qi, idx]
    order = np.argsort(-sims, kind="stable")
    return [(int(idx[j]), float(sims[j])) for j in order]


def rank_categories(ranked: list[tuple[int, float]], cat_of: list[str], k: int = K_CAND) -> list[tuple[str, float]]:
    """Categories by the highest similarity of any of their photos (first k)."""
    out, seen = [], set()
    for j, s in ranked:
        c = cat_of[j]
        if c not in seen:
            seen.add(c); out.append((c, s))   # noqa: E702
            if len(out) == k:
                break
    return out


def cut_words(text: str, n: int = CASE_WORDS) -> str:
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def candx_context(cands: list[dict], cases: list[dict]) -> tuple[str, list[int], list[int]]:
    """Context text, the line index of each candidate and of each reference case."""
    lines = [HEAD]
    cand_lines, case_lines = [], []
    for i, c in enumerate(cands, 1):
        cand_lines.append(len(lines)); lines.append(f"{i}. {c['name']} (similarity {c['sim']:.2f})")   # noqa: E702
    lines.append(CASES_HEAD)
    for i, h in enumerate(cases, 1):
        case_lines.append(len(lines)); lines.append(f"{i}. Q: {h['question']} A: {cut_words(h['answer'])}")   # noqa: E702
    lines.append(TAIL)
    return "\n".join(lines), cand_lines, case_lines


def photo1_choice(q_path: str, category: str, train_by_cat: dict[str, list[str]], is_dup) -> str | None:
    """The first other train photo (sorted file names) of the query's category that is not a near-duplicate."""
    for p in train_by_cat.get(category, []):
        if p != q_path and not is_dup(q_path, p):
            return p
    return None


# ---------------------------------------------------------------- the memory
class Memory:
    def __init__(self, turns: list[dict], extra_paths: list[str], I: dict, C: dict, T: dict):
        from agrivlm.data import category_from_image
        self.turns, self.T, self.I, self.C = turns, T, I, C
        self.train_paths = sorted({t["image_path"] for t in turns})
        tset = set(self.train_paths)
        self.paths = self.train_paths + sorted({p for p in extra_paths if p not in tset})
        self.pos = {p: i for i, p in enumerate(self.paths)}
        self.by_name = {Path(p).name: i for i, p in enumerate(self.paths)}
        self.cat = [category_from_image(Path(p).name) for p in self.paths]
        D = np.stack([I[p] for p in self.paths]).astype(np.float32)
        Cm = np.stack([C[p] for p in self.paths]).astype(np.float32)
        self.S = D @ D.T
        self.ND = (Cm @ Cm.T) >= NEAR_DUP
        self.n_train = len(self.train_paths)
        self.by_img: dict[str, list[dict]] = collections.defaultdict(list)
        self.idc: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for t in turns:
            self.by_img[t["image_path"]].append(t)
            a = id_short_answer(t["question"], t["answer"])
            if a:
                self.idc[t["image_path"]][a] += 1
        self.train_by_cat: dict[str, list[str]] = collections.defaultdict(list)
        for p in self.train_paths:
            self.train_by_cat[self.cat[self.pos[p]]].append(p)

    def mask(self, cats: set[str] | None, extra: list[str] = ()) -> np.ndarray:
        m = np.zeros(len(self.paths), dtype=bool)
        for i in range(self.n_train):
            if cats is None or self.cat[i] in cats:
                m[i] = True
        for p in extra:
            m[self.pos[p]] = True
        return m

    def is_dup(self, a: str, b: str) -> bool:
        return bool(self.ND[self.pos[a], self.pos[b]])

    def candx(self, q_path: str, question: str, mask: np.ndarray) -> dict:
        ranked = rank_photos(self.pos[q_path], mask, self.S, self.ND)
        cats = rank_categories(ranked, self.cat)
        counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for j, _ in ranked:
            counts[self.cat[j]].update(self.idc.get(self.paths[j], {}))
        cands = [{"category": c, "name": most_common_name(counts[c], c), "sim": round(s, 4)} for c, s in cats]
        qv = self.T[question]
        cases = []
        for j, s in ranked[:K_CASES]:
            best = max(self.by_img[self.paths[j]], key=lambda t: float(self.T[t["question"]] @ qv))
            cases.append({**best, "sim": s})
        ctx, cand_lines, case_lines = candx_context(cands, cases)
        return {"context": ctx, "candidates": cands, "_cand_lines": cand_lines, "_case_lines": case_lines,
                "retrieved": [{"uid": h["uid"], "image": h["image"], "category": self.cat[self.pos[h["image_path"]]],
                               "sim": round(h["sim"], 4)} for h in cases]}

    def raw(self, queries: list[dict], key: str, mask: np.ndarray) -> list[dict]:
        """Plan-13 raw cases (``memory_retrieve.retrieve``, k = 5, own photo and near-duplicates removed)."""
        mem = {self.paths[i] for i in np.nonzero(mask)[0]}
        db = [t for t in self.turns if t["image_path"] in mem]
        rows, _ = mr13.retrieve(queries, key, db, self.I, self.T, K_RAW, exclude_own=True, C=self.C)
        for r in rows:
            for h in r["retrieved"]:
                h["category"] = self.cat[self.by_name[h["image"]]]
        return rows


def own_lines(rec: dict, category: str) -> list[int]:
    """Context line indices of the turn's own category: its candidate line and its own-category case lines."""
    out = [li for li, c in zip(rec["_cand_lines"], rec["candidates"]) if c["category"] == category]
    out += [li for li, h in zip(rec["_case_lines"], rec["retrieved"]) if h["category"] == category]
    return out


def public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def dump(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="cache/f13/emb_vqa.npz")
    ap.add_argument("--view", default="dinov2_l_cls")
    ap.add_argument("--settings", default="full,fold0,fold1,fold2,fold3,fold4")
    ap.add_argument("--cache-dir", default="cache/f14")
    ap.add_argument("--out-dir", default="outputs/f14")
    ap.add_argument("--text-cache-ro", default="cache/f13/text_emb.npz", help="read only (plan 13)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if a.device == "cuda":
        from agrivlm.vlm import claim_gpu
        claim_gpu()
    from agrivlm.cct import category_names
    from agrivlm.data import build_train_pairs, load_vqa_bench, val_images
    cache, out = Path(a.cache_dir), Path(a.out_dir)
    (cache / "ctx").mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)   # noqa: E702

    turns = build_train_pairs(ROOT, ("vqa",))                       # all VQA train turns (validation included)
    test = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    for r in test:
        r["image_path"] = str(ROOT / "vqa/images" / r["image"])
    val = val_images(ROOT)
    train_imgs = {t["image"]: t for t in turns}
    test_imgs = {r["image"]: r for r in test}
    if set(train_imgs) & set(test_imgs):
        raise SystemExit("train and test image names overlap")
    z = np.load(a.emb, allow_pickle=True)
    I = dict(zip(z["paths"].tolist(), z[a.view].astype(np.float32)))
    C = dict(zip(z["paths"].tolist(), z["clip"].astype(np.float32)))
    zt = np.load(a.text_cache_ro, allow_pickle=True)
    T = dict(zip(zt["texts"].tolist(), zt["emb"]))
    need = {t["question"] for t in turns} | {r["question"] for r in test} | {CANON_Q}
    missing = sorted(need - set(T))
    if missing:
        T.update(mr13.text_embeddings(missing, cache / "text_emb.npz", a.device))
    T = {k: np.asarray(v, dtype=np.float32) for k, v in T.items()}

    M = Memory(turns, [r["image_path"] for r in test], I, C, T)
    cats_all = sorted({t["category"] for t in turns} | {r["category"] for r in test})
    print(f"{len(turns)} train turns, {len(train_imgs)} train photos ({len(val)} validation), {len(test)} test questions, "
          f"{len(test_imgs)} test photos, {len(cats_all)} categories", flush=True)

    # names and folds
    gold = category_names([*turns, *test])
    gold = {c: gold.get(c) or [category_words(c)] for c in cats_all}
    canon = {}
    for c in cats_all:
        cnt = collections.Counter()
        for p in M.train_by_cat.get(c, []):
            cnt.update(M.idc.get(p, {}))
        canon[c] = most_common_name(cnt, c)
    (cache / "names.json").write_text(json.dumps({"gold": gold, "canonical": canon}, indent=1, ensure_ascii=False))
    folds = make_folds(cats_all)
    (out / "folds.json").write_text(json.dumps({"seed": FOLD_SEED, "folds": folds}, indent=1))
    for k, f in enumerate(folds):
        (cache / f"heldout_fold{k}.json").write_text(json.dumps(f))
    print("fold sizes", [len(f) for f in folds], flush=True)

    stats = json.loads((out / "candidate_stats.json").read_text()) if (out / "candidate_stats.json").exists() else {}
    for setting in a.settings.split(","):
        held = set() if setting == "full" else set(folds[int(setting.removeprefix("fold"))])
        seen = set(cats_all) - held
        # evaluation items
        items = []
        if setting == "full":
            for im, r in sorted(test_imgs.items()):
                items.append((im, r, "test", "seen"))
            for im, t in sorted(train_imgs.items()):
                if im in val:
                    items.append((im, t, "train", "cal"))
        else:
            for im, r in sorted(test_imgs.items()):
                items.append((im, r, "test", "novel" if r["category"] in held else "seen"))
            for im, t in sorted(train_imgs.items()):
                if t["category"] in held:
                    items.append((im, t, "train", "novel"))
                elif im in val:
                    items.append((im, t, "train", "cal"))
        items = [{"item_id": im, "image": im, "image_path": r["image_path"], "category": r["category"], "split": sp,
                  "role": role, "question": CANON_Q} for im, r, sp, role in items]
        dump(cache / f"items_{setting}.jsonl", items)
        vqa = [{"question_id": r["question_id"], "image_path": r["image_path"], "question": r["question"],
                "category": r["category"]} for r in test]

        # memories: name -> function(query) -> (mask, extra photo or None)
        def mem_fn(name: str):
            if name == "all" or name == "full":
                m = M.mask(None)
                return lambda q: (m, None)
            m_seen = M.mask(seen)
            if name == "seen":
                return lambda q: (m_seen, None)

            def photo1(q):
                if q["category"] not in held:
                    return m_seen, None
                p = photo1_choice(q["image_path"], q["category"], M.train_by_cat, M.is_dup)
                return (M.mask(seen, [p]) if p else m_seen), p
            return photo1
        memories = ["all"] if setting == "full" else ["seen", "photo1", "full"]
        st = stats.setdefault(setting, {"held_out": sorted(held), "items": {}, "train": {}})
        st["items"] = {}
        for qname, qs, key in (("items", items, "item_id"), ("vqa", vqa, "question_id")):
            for mem in memories:
                fn = mem_fn(mem)
                cx, groups = [], collections.defaultdict(list)
                for q in qs:
                    mask, extra = fn(q)
                    rec = M.candx(q["image_path"], q["question"], mask)
                    rec = {key: q[key], **public(rec)}
                    if mem == "photo1":
                        rec["photo1"] = Path(extra).name if extra else None
                    cx.append(rec)
                    groups[extra].append(q)
                raw = {}
                for extra, gq in groups.items():
                    mask = fn(gq[0])[0]
                    for r in M.raw(gq, key, mask):
                        raw[r[key]] = r
                raw_rows = []
                for rec in cx:
                    r = raw[rec[key]]
                    raw_rows.append({key: rec[key], "context": r["context"], "candidates": rec["candidates"],
                                     "retrieved": r["retrieved"], **({"photo1": rec["photo1"]} if mem == "photo1" else {})})
                dump(cache / "ctx" / f"{qname}_{setting}_{mem}_candx.jsonl", cx)
                dump(cache / "ctx" / f"{qname}_{setting}_{mem}_raw.jsonl", raw_rows)
                if qname == "items":
                    for role in ("novel", "seen", "cal"):
                        sel = [(q, rec, rr) for q, rec, rr in zip(qs, cx, raw_rows) if q["role"] == role]
                        if not sel:
                            continue
                        r1 = np.mean([rec["candidates"][0]["category"] == q["category"] for q, rec, _ in sel])
                        r5 = np.mean([q["category"] in [c["category"] for c in rec["candidates"]] for q, rec, _ in sel])
                        raw_any = np.mean([any(h["category"] == q["category"] for h in rr["retrieved"]) for q, _, rr in sel])
                        d = {"n": len(sel), "recall@1": round(float(r1), 4), "recall@5": round(float(r5), 4),
                             "raw_cases_any_own_category": round(float(raw_any), 4)}
                        if mem == "photo1" and role == "novel":
                            d["no_photo_available"] = int(sum(rec["photo1"] is None for _, rec, _ in sel))
                        st["items"][f"{mem}/{role}"] = d
                        print(setting, mem, role, d, flush=True)
        # training contexts: every non-validation train turn of the training categories; memory = their train photos
        tr = [t for t in turns if t["category"] in seen and t["image"] not in val]
        m_train = M.mask(seen)
        rows = []
        for t in tr:
            rec = M.candx(t["image_path"], t["question"], m_train)
            own = t["category"] in [c["category"] for c in rec["candidates"]]
            rows.append({"uid": t["uid"], **public(rec), "cct_lines": own_lines(rec, t["category"]) if own else [],
                         "own_in_candidates": own})
        dump(cache / "ctx" / f"train_{setting}.jsonl", rows)
        if setting == "full":   # RAFT reference (raft_s0): plan-13 raw cases, same memory, no names guaranteed
            dump(cache / "ctx" / "train_full_raw.jsonl",
                 [{"uid": r["uid"], "context": r["context"], "retrieved": r["retrieved"]}
                  for r in M.raw([{**t} for t in tr], "uid", m_train)])
        own_mention = [r for r, t in zip(rows, tr) if r["own_in_candidates"]]
        st["train"] = {"turns": len(rows), "own_in_candidates": round(len(own_mention) / max(1, len(rows)), 4),
                       "own_top1": round(float(np.mean([r["candidates"][0]["category"] == t["category"]
                                                        for r, t in zip(rows, tr)])), 4),
                       "mean_cct_lines": round(float(np.mean([len(r["cct_lines"]) for r in own_mention] or [0])), 3)}
        print(setting, "train", st["train"], flush=True)
        (out / "candidate_stats.json").write_text(json.dumps(stats, indent=1))
    ex = json.loads((cache / "ctx" / f"items_{a.settings.split(',')[0]}_{'all' if a.settings.startswith('full') else 'full'}_candx.jsonl")
                    .read_text().splitlines()[0])
    print("example candx context:\n" + ex["context"])


if __name__ == "__main__":
    main()
