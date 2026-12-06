"""Plan 12 (RAG), step 1 (workq): retrieval files for VQA-Bench queries from the *training* data only.

Retriever: CLIP ViT-L/14 (openai/clip-vit-large-patch14) image embeddings; question embeddings from its text tower.
Rule (fixed before any result): rank database images by cosine similarity to the query image; for each
image keep its one training turn whose question is most similar to the query question; take the top-k
images. The retrieved turns become a short text block put before the question (no extra images, so the
prompt stays cheap for the edge model). Answers longer than ANSWER_WORDS words are cut.

Database = the same data used for fine-tuning: VQA-Bench train turns (``vqa``) and optionally the
instruction set (``vqa+inst``). For validation queries the validation images are removed from the
database (``exclude_val``). ``--near-dup T`` additionally removes, per query, database images with
cosine similarity >= T (near-duplicate check). Every file stores the retrieved uids and similarities.

  python future/12_rag/retrieve.py --out-dir outputs/f12/rag
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ANSWER_WORDS = 40
RETRIEVER = "openai/clip-vit-large-patch14"
HEADER = "Reference cases from the training data with similar images (use them only if they are relevant):"


def context_block(hits: list[dict]) -> str:
    lines = [HEADER]
    for i, h in enumerate(hits, 1):
        a = h["answer"].split()
        a = " ".join(a[:ANSWER_WORDS]) + (" ..." if len(a) > ANSWER_WORDS else "")
        lines.append(f"{i}. Q: {h['question']} A: {a}")
    return "\n".join(lines) + "\nNow answer the question about the new image."


@torch.no_grad()
def embed_images(model, proc, paths: list[str], bs: int = 64) -> np.ndarray:
    from agrivlm.vlm import load_image
    out = []
    for i in range(0, len(paths), bs):
        ims = [load_image(p) for p in paths[i: i + bs]]
        x = proc(images=ims, return_tensors="pt").to(model.device)
        e = model.get_image_features(**x)
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        if (i // bs) % 50 == 0:
            print(f"  images {i + len(ims)}/{len(paths)}", flush=True)
    return np.concatenate(out)


@torch.no_grad()
def embed_texts(model, proc, texts: list[str], bs: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        x = proc(text=texts[i: i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(model.device)
        e = model.get_text_features(**x)
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data/agri_llava")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache", default="cache/f12/emb.npz")
    ap.add_argument("--ks", default="1,3,5")
    ap.add_argument("--near-dup", type=float, default=0.95)
    ap.add_argument("--exclude-categories", help="JSON list: drop these categories' VQA turns from the database")
    ap.add_argument("--tag", default="", help="suffix for output names (e.g. a held-out split)")
    ap.add_argument("--train-config", help="RAFT: also write retrieval for every training turn with this config, "
                    "e.g. vqa_inst_k3 (database = same source, the turn's own image excluded)")
    ap.add_argument("--limit", type=int, help="smoke test: first N queries and a small database")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu only for cpuq smoke tests")
    a = ap.parse_args()

    from agrivlm.vlm import claim_gpu
    dev = claim_gpu() if a.device == "cuda" else torch.device("cpu")
    from transformers import AutoModel, AutoProcessor

    from agrivlm.data import build_train_pairs, load_val_rows, load_vqa_bench, val_images
    root = Path(a.data).expanduser()
    excl = set(json.loads(Path(a.exclude_categories).read_text())) if a.exclude_categories else None
    db_all = build_train_pairs(root, ("vqa", "instruct"), exclude_categories=excl)
    test = load_vqa_bench(root / "vqa/agri_llava_vqa_test_question.jsonl", root / "vqa/agri_llava_vqa_test_answer.json")
    val = load_val_rows(root)
    for r in test:
        r["image_path"] = str(root / "vqa/images" / r["image"])
    for r in val:
        r["image_path"] = str(root / "vqa/images" / r["image"])
    if a.limit:
        test, val = test[: a.limit], val[: a.limit]
        db_all = db_all[:2000]
    vimg = val_images(root)

    model = AutoModel.from_pretrained(RETRIEVER, dtype=torch.float16 if a.device == "cuda" else torch.float32).to(dev).eval()
    proc = AutoProcessor.from_pretrained(RETRIEVER)
    cache = Path(a.cache)
    img_paths = sorted({p["image_path"] for p in db_all} | {r["image_path"] for r in test + val})
    texts = sorted({p["question"] for p in db_all} | {r["question"] for r in test + val})
    if cache.exists() and not a.limit:
        z = np.load(cache, allow_pickle=True)
        I = dict(zip(z["img_paths"].tolist(), z["img_emb"])); T = dict(zip(z["texts"].tolist(), z["txt_emb"]))
        missing_i = [p for p in img_paths if p not in I]; missing_t = [t for t in texts if t not in T]
        if missing_i:
            I.update(zip(missing_i, embed_images(model, proc, missing_i)))
        if missing_t:
            T.update(zip(missing_t, embed_texts(model, proc, missing_t)))
    else:
        I = dict(zip(img_paths, embed_images(model, proc, img_paths)))
        T = dict(zip(texts, embed_texts(model, proc, texts)))
        if not a.limit:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, img_paths=np.array(list(I)), img_emb=np.stack(list(I.values())),
                     texts=np.array(list(T), dtype=object), txt_emb=np.stack(list(T.values())))

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ks = [int(k) for k in a.ks.split(",")]
    stats = {}
    for split, queries in (("val", val), ("test", test)):
        for src in ("vqa", "vqa+inst"):
            db = [p for p in db_all if (src == "vqa+inst" or p["uid"].startswith("vqa:"))
                  and not (split == "val" and p["uid"].startswith("vqa:") and p["image"] in vimg)]
            dimgs = sorted({p["image_path"] for p in db})
            by_img: dict[str, list[dict]] = {}
            for p in db:
                by_img.setdefault(p["image_path"], []).append(p)
            DI = np.stack([I[p] for p in dimgs])
            for nd in (None, a.near_dup):
                if nd is not None and split == "val":
                    continue
                files = {k: [] for k in ks}
                top = []
                for r in queries:
                    sims = DI @ I[r["image_path"]]
                    if r["image_path"] in by_img:                   # never retrieve the query image itself
                        sims[dimgs.index(r["image_path"])] = -2
                    order = np.argsort(-sims)
                    top.append(float(sims[order[0]]))
                    if nd is not None:
                        order = [j for j in order if sims[j] < nd]
                    qv = T[r["question"]]
                    hits = []
                    for j in order[: max(ks)]:
                        turns = by_img[dimgs[j]]
                        best = max(turns, key=lambda p: float(T[p["question"]] @ qv))
                        hits.append({"uid": best["uid"], "image": best["image"], "question": best["question"],
                                     "answer": best["answer"], "sim": float(sims[j]), "qsim": float(T[best["question"]] @ qv)})
                    for k in ks:
                        files[k].append({"question_id": r["question_id"], "context": context_block(hits[:k]),
                                         "retrieved": [{kk: h[kk] for kk in ("uid", "image", "sim", "qsim")} for h in hits[:k]]})
                for k in ks:
                    name = f"{split}_{src.replace('+', '_')}_k{k}{'_nd' if nd else ''}{a.tag}.jsonl"
                    (out / name).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in files[k]) + "\n")
                t = np.array(top)
                stats[f"{split}_{src}{'_nd' if nd else ''}"] = {
                    "db_turns": len(db), "db_images": len(dimgs), "queries": len(queries),
                    "top1_sim_quantiles": np.quantile(t, [0, .25, .5, .75, .9, 1]).round(4).tolist(),
                    "frac_top1_sim_ge_near_dup": float((t >= a.near_dup).mean())}
                print(split, src, "nd" if nd else "", stats[f"{split}_{src}{'_nd' if nd else ''}"], flush=True)
    if a.train_config:   # RAFT: leave-own-image-out retrieval for every training turn
        src = "vqa+inst" if a.train_config.startswith("vqa_inst") else "vqa"
        k = int(a.train_config.rsplit("_k", 1)[1])
        db = [p for p in db_all if src == "vqa+inst" or p["uid"].startswith("vqa:")]
        dimgs = sorted({p["image_path"] for p in db}); pos = {p: j for j, p in enumerate(dimgs)}
        by_img = {}
        for p in db:
            by_img.setdefault(p["image_path"], []).append(p)
        DI = np.stack([I[p] for p in dimgs])
        rows, top = [], []
        for q in db_all:
            sims = DI @ I[q["image_path"]]
            if q["image_path"] in pos:
                sims[pos[q["image_path"]]] = -2
            order = np.argsort(-sims)[:k]
            top.append(float(sims[order[0]]))
            qv = T[q["question"]]; hits = []
            for j in order:
                best = max(by_img[dimgs[j]], key=lambda p: float(T[p["question"]] @ qv))
                hits.append({"uid": best["uid"], "image": best["image"], "question": best["question"], "answer": best["answer"],
                             "sim": float(sims[j]), "qsim": float(T[best["question"]] @ qv)})
            rows.append({"uid": q["uid"], "context": context_block(hits),
                         "retrieved": [{kk: h[kk] for kk in ("uid", "image", "sim", "qsim")} for h in hits]})
        (out / f"train_{a.train_config}{a.tag}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
        stats[f"train_{a.train_config}"] = {"queries": len(rows), "top1_sim_quantiles": np.quantile(top, [0, .25, .5, .75, .9, 1]).round(4).tolist()}
        print("train retrieval", stats[f"train_{a.train_config}"], flush=True)
    (out / f"stats{a.tag}.json").write_text(json.dumps(stats, indent=1))
    ex = json.loads((out / f"test_vqa_k3{a.tag}.jsonl").read_text().splitlines()[0])
    print("example context:\n" + ex["context"])


if __name__ == "__main__":
    main()
