"""Plan 13: case-memory retrieval files for VQA-Bench, per held-out split, for several memory contents.

Same selection rule as plan 12 (``future/12_rag/retrieve.py``, fixed before its results): rank memory images by
cosine similarity of their image embeddings to the query image; per image keep its training turn whose question
is closest to the query question (CLIP text embeddings); the top-k images give the context block
(``context_block`` of plan 12, unchanged). Only the image embedding view can differ (``--view``).

Memories for split s (H_s = its held-out categories; VQA-Bench train turns only):
  seen    categories not in H_s -- what the student was trained on
  full    every category        -- seen + all expert-labelled cases of the new categories
  seen+n  seen + the turns of the first n images (sorted by file name) of every category in H_s
With ``--split none`` there is one memory, ``full`` (the in-distribution setting).
RAFT training contexts: every training turn of the student (seen VQA turns), memory = seen, own image excluded.

Outputs in --out-dir: ``test_<memory>_<tag>.jsonl`` (question_id, context, retrieved uids/images/sims/qsims),
``train_<tag>.jsonl`` (uid, context) and ``stats_<tag>.json``.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("~/data/agri_llava").expanduser()
NEAR_DUP = 0.95   # plan-12 near-duplicate threshold (CLIP ViT-L/14 cosine)
_spec = importlib.util.spec_from_file_location("rag12", Path(__file__).resolve().parents[1] / "12_rag" / "retrieve.py")
rag12 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rag12)   # noqa: E702


def text_embeddings(texts: list[str], cache: Path, device: str) -> dict[str, np.ndarray]:
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["texts"].tolist(), z["emb"]))
    missing = sorted({t for t in texts if t not in have})
    if missing:
        from transformers import AutoModel, AutoProcessor
        dt = torch.float16 if device == "cuda" else torch.float32
        m = AutoModel.from_pretrained(rag12.RETRIEVER, dtype=dt).to(device).eval()
        p = AutoProcessor.from_pretrained(rag12.RETRIEVER)
        have.update(zip(missing, rag12.embed_texts(m, p, missing)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, texts=np.array(list(have), dtype=object), emb=np.stack(list(have.values())))
    return have


def build_db(turns: list[dict], allowed: set[str] | None, novel: set[str], shots: int | None) -> list[dict]:
    """Seen turns (category in ``allowed`` or all when None) + for novel categories the first ``shots`` images."""
    keep_imgs: dict[str, set[str]] = {}
    if shots:
        for c in novel:
            imgs = sorted({t["image"] for t in turns if t["category"] == c})
            keep_imgs[c] = set(imgs[:shots])
    out = []
    for t in turns:
        c = t["category"]
        if allowed is None or c in allowed:
            out.append(t)
        elif c in keep_imgs and t["image"] in keep_imgs[c]:
            out.append(t)
    return out


def retrieve(queries: list[dict], key: str, db: list[dict], I: dict, T: dict, k: int, exclude_own: bool,
             C: dict | None = None) -> tuple[list, list]:
    """Top-k memory images per query. ``C`` (CLIP embeddings): drop memory images that are near-duplicates of the
    query (cosine >= NEAR_DUP), as for a new photo that is not a copy of a stored one."""
    dimgs = sorted({p["image_path"] for p in db})
    pos = {p: j for j, p in enumerate(dimgs)}
    by_img: dict[str, list[dict]] = {}
    for p in db:
        by_img.setdefault(p["image_path"], []).append(p)
    DI = np.stack([I[p] for p in dimgs])
    DC = np.stack([C[p] for p in dimgs]) if C is not None else None
    rows, fam = [], []
    for r in queries:
        sims = DI @ I[r["image_path"]]
        if exclude_own and r["image_path"] in pos:
            sims[pos[r["image_path"]]] = -2.0
        if DC is not None:
            sims[(DC @ C[r["image_path"]]) >= NEAR_DUP] = -2.0
        order = np.argsort(-sims, kind="stable")
        qv = T[r["question"]]
        hits = []
        for j in order[:k]:
            best = max(by_img[dimgs[j]], key=lambda p: float(T[p["question"]] @ qv))
            hits.append({"uid": best["uid"], "image": best["image"], "question": best["question"], "answer": best["answer"],
                         "sim": float(sims[j]), "qsim": float(T[best["question"]] @ qv)})
        rows.append({key: r[key], "context": rag12.context_block(hits),
                     "retrieved": [{kk: h[kk] for kk in ("uid", "image", "sim", "qsim")} for h in hits]})
        s = np.sort(sims)[::-1]
        fam.append([float(s[0]), float(s[:3].mean()), float(s[:5].mean())])
    return rows, fam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="npz with paths + image views (explore.py / embed step)")
    ap.add_argument("--view", required=True)
    ap.add_argument("--split", required=True, help="0|1|2 (held-out split) or none")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--shots", default="1,2", help="seen+n memories to write")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text-cache", default="cache/f13/text_emb.npz")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if a.device == "cuda":
        from agrivlm.vlm import claim_gpu
        claim_gpu()
    from agrivlm.data import build_train_pairs, category_from_image, load_vqa_bench
    turns = build_train_pairs(ROOT, ("vqa",))
    test = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    for r in test:
        r["image_path"] = str(ROOT / "vqa/images" / r["image"])
    z = np.load(a.emb, allow_pickle=True)
    I = dict(zip(z["paths"].tolist(), z[a.view].astype(np.float32)))
    C = dict(zip(z["paths"].tolist(), z["clip"].astype(np.float32)))
    miss = [p for p in {t["image_path"] for t in turns} | {r["image_path"] for r in test} if p not in I]
    if miss:
        raise SystemExit(f"{len(miss)} images have no embedding, e.g. {miss[:2]}")
    T = text_embeddings([t["question"] for t in turns] + [r["question"] for r in test], Path(a.text_cache), a.device)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    tag = "full" if a.split == "none" else f"split{a.split}"
    if a.split == "none":
        held: set[str] = set()
        mems = {"full": build_db(turns, None, set(), None)}
    else:
        held = set(json.loads((ROOT / f"heldout_categories_split{a.split}.json").read_text()))
        seen = {t["category"] for t in turns} - held
        mems = {"seen": build_db(turns, seen, held, None), "full": build_db(turns, None, held, None)}
        for n in [int(x) for x in a.shots.split(",") if x]:
            mems[f"seen+{n}"] = build_db(turns, seen, held, n)
    stats = {"view": a.view, "k": a.k, "held_out": sorted(held), "memories": {}}
    feats = {}
    cat = {r["question_id"]: r["category"] for r in test}
    for name, db in mems.items():
        for nd in (False, True):   # as stored / near-duplicates of the query removed (the default in the paper)
            mname = f"{name}_nd" if nd else name
            rows, fam = retrieve(test, "question_id", db, I, T, a.k, exclude_own=False, C=C if nd else None)
            (out / f"test_{mname}_{tag}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
            feats[mname] = fam
            top_same = [category_from_image(rows[i]["retrieved"][0]["image"]) == cat[r["question_id"]] for i, r in enumerate(test)]
            any_same = [any(category_from_image(h["image"]) == cat[r["question_id"]] for h in rows[i]["retrieved"])
                        for i, r in enumerate(test)]
            stats["memories"][mname] = {"turns": len(db), "images": len({t["image"] for t in db}),
                                        "top1_same_category": float(np.mean(top_same)),
                                        "topk_any_same_category": float(np.mean(any_same))}
            print(tag, mname, stats["memories"][mname], flush=True)
    # RAFT training contexts: the student's own training turns, memory = what it is trained on; the turn's own image
    # and its near-duplicates are excluded (the student must learn to use similar cases, not copies)
    train_db = mems["seen"] if a.split != "none" else mems["full"]
    rows, _ = retrieve(train_db, "uid", train_db, I, T, a.k, exclude_own=True, C=C)
    (out / f"train_{tag}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
    stats["train_turns"] = len(rows)
    (out / f"stats_{tag}.json").write_text(json.dumps(stats, indent=1))
    np.savez(out / f"familiarity_{tag}.npz", question_id=np.array([r["question_id"] for r in test]),
             **{k.replace("+", "_"): np.array(v) for k, v in feats.items()})
    print("example context:\n" + json.loads((out / f"test_{list(mems)[0]}_{tag}.jsonl").read_text().splitlines()[0])["context"])


if __name__ == "__main__":
    main()
