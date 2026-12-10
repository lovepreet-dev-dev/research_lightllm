"""Plan 13 retrieval diagnosis (cpuq), written after the main run (2026-12-10). Exploratory: it chooses nothing on
test data and changes no pre-registered number.

Question: is the photo search the bottleneck for answering about new categories from the case memory?

Part 1, training images only. Leave-one-image-out over the VQA-Bench training images: the memory is every other
training image minus the query's near-duplicates (CLIP cosine >= 0.95), as in the `full_nd` memory.
  - how many same-category images each query still has in the memory (the ceiling of any image search);
  - image retrieval per view: top-1 image of the same category, any of the top 5;
  - category ranking (top-1 / top-5 category correct) for: nearest image per category (max), mean of the two
    nearest images per category, z-scored sum of DINOv2-L CLS + CLIP, sum of all views, CLIP zero-shot matching
    of the photo with the category name ("a photo of rice hispa"; needs no stored photo), and image + name fusion;
  - how often a training image has a turn whose question/answer names its category (a case can only teach the
    name if its text contains it).
Part 2, existing test predictions, post hoc. New-category open questions (3 splits, seed-averaged scores) split by
whether the `full_nd` context holds a same-category case and whether it names the category; mean open score per
group for SFT (no memory / full memory), RAFT, RAFT+CCT and the student retrained on all categories.
Writes outputs/f13/diag_retrieval.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import NEAR_DUP, OLD, SEEDS, SPLITS, Data, paired_p  # noqa: E402,F401

from agrivlm.cct import category_names, mentions  # noqa: E402
from agrivlm.data import category_from_image  # noqa: E402

O = Path("outputs/f13")


def zs(S: np.ndarray) -> np.ndarray:
    """Standardise a similarity matrix over its finite entries (so views can be added)."""
    f = np.isfinite(S)
    return np.where(f, (S - S[f].mean()) / S[f].std(), -np.inf)


def cat_scores(S: np.ndarray, cat: np.ndarray, cats: list[str], how: str) -> np.ndarray:
    """Query x category score from a query x memory-image similarity matrix (-inf = not in the memory)."""
    out = np.full((S.shape[0], len(cats)), -np.inf)
    for j, c in enumerate(cats):
        Sc = S[:, cat == c]
        if Sc.shape[1] == 0:
            continue
        if how == "max":
            out[:, j] = Sc.max(1)
        else:   # mean of the two nearest (one if only one is left)
            top = -np.sort(-Sc, 1)[:, :2]
            n = np.isfinite(top).sum(1)
            out[:, j] = np.where(n > 0, np.where(np.isfinite(top), top, 0).sum(1) / np.maximum(n, 1), -np.inf)
    return out


def rank_acc(score: np.ndarray, truth: np.ndarray) -> dict:
    order = np.argsort(-score, 1)
    r = (order == truth[:, None]).argmax(1)
    return {"top1": float((r == 0).mean()), "top5": float((r < 5).mean())}


def part1(D: Data) -> dict:
    cat = D.tr_cat
    cats = sorted(set(cat))
    truth = np.array([cats.index(c) for c in cat])
    dup = D.dup_tr                                       # includes the diagonal
    out = {"n_images": int(len(cat)), "n_categories": len(cats)}
    per_cat = np.array([(cat == c).sum() for c in cats])
    left = np.array([((cat == cat[i]) & ~dup[i]).sum() for i in range(len(cat))])
    out["images_per_category"] = {"mean": float(per_cat.mean()), "median": float(np.median(per_cat)),
                                  "min": int(per_cat.min()), "max": int(per_cat.max())}
    out["queries_with_same_category_in_memory"] = float((left > 0).mean())
    out["same_category_images_left_mean"] = float(left.mean())
    sims = {}
    for v, (Xtr, _) in D.views.items():
        S = Xtr @ Xtr.T
        S[dup] = -np.inf
        sims[v] = S
        order = np.argsort(-S, 1)[:, :5]
        out.setdefault("image_retrieval", {})[v] = {"top1_same": float((cat[order[:, 0]] == cat).mean()),
                                                    "top5_any_same": float((cat[order] == cat[:, None]).any(1).mean())}
    rows = {}
    for v in ("dinov2_l_cls", "clip"):
        rows[f"{v}: nearest image"] = cat_scores(sims[v], cat, cats, "max")
        rows[f"{v}: mean of 2 nearest"] = cat_scores(sims[v], cat, cats, "mean2")
    two = zs(sims["dinov2_l_cls"]) + zs(sims["clip"])
    allv = sum(zs(S) for S in sims.values())
    rows["DINOv2-L + CLIP (z-sum): nearest image"] = cat_scores(two, cat, cats, "max")
    rows["all views (z-sum): nearest image"] = cat_scores(allv, cat, cats, "max")
    # CLIP zero-shot with the category name (the image-text space of the same CLIP ViT-L/14)
    import torch
    from transformers import AutoModel, AutoProcessor
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "12_rag"))
    from retrieve import RETRIEVER, embed_texts
    m = AutoModel.from_pretrained(RETRIEVER, dtype=torch.float32).eval()
    p = AutoProcessor.from_pretrained(RETRIEVER)
    T = embed_texts(m, p, [f"a photo of {c.replace('_', ' ')}" for c in cats])
    name = D.views["clip"][0] @ T.T.astype(np.float64)
    rows["CLIP zero-shot: category name only"] = name
    img = rows["DINOv2-L + CLIP (z-sum): nearest image"]
    zi = (img - img[np.isfinite(img)].mean()) / img[np.isfinite(img)].std()
    zn = (name - name.mean()) / name.std()
    for lam in (0.25, 0.5, 1.0, 2.0):
        rows[f"image (z-sum) + {lam} x name"] = np.where(np.isfinite(zi), zi, -1e9) + lam * zn
    out["category_ranking"] = {k: rank_acc(v, truth) for k, v in rows.items()}
    names = category_names(D.train)
    by_img: dict[str, list[dict]] = {}
    for t in D.train:
        by_img.setdefault(t["image_path"], []).append(t)
    named = [any(mentions(t["question"] + " " + t["answer"], names.get(t["category"], [])) for t in by_img[pth])
             for pth in D.tr_imgs]
    out["images_with_a_naming_turn"] = float(np.mean(named))
    out["turns_naming_their_category"] = float(np.mean(
        [mentions(t["question"] + " " + t["answer"], names.get(t["category"], [])) for t in D.train]))
    return out


def part2(D: Data) -> dict:
    names = category_names(D.train)
    methods = {"SFT, no memory": "split{s}/sft_s{seed}.jsonl", "SFT + full memory": "split{s}/sft_s{seed}_full_nd.jsonl",
               "RAFT + full memory": "split{s}/raft_s{seed}_full_nd.jsonl",
               "RAFT+CCT + full memory": "split{s}/cct_s{seed}_full_nd.jsonl",
               "SFT retrained on all categories": "../f08/vqa_e5_s{seed}.jsonl"}
    qi = {r["question_id"]: i for i, r in enumerate(D.test)}
    groups: dict[str, list] = {}
    scores: dict[str, list] = {m: [] for m in methods}
    for s in SPLITS:
        ctx = {}
        for line in (O / f"rag/test_full_nd_split{s}.jsonl").read_text().splitlines():
            x = json.loads(line)
            ctx[qi[x["question_id"]]] = x
        mask = D.nov_q[s] & ~D.closed
        idx = np.where(mask)[0]
        for i in idx:
            c = D.test[i]["category"]
            x = ctx[i]
            hit = any(category_from_image(h["image"]) == c for h in x["retrieved"])
            top1 = category_from_image(x["retrieved"][0]["image"]) == c
            nm = mentions(x["context"], names.get(c, []))
            groups.setdefault("hit", []).append(hit)
            groups.setdefault("top1", []).append(top1)
            groups.setdefault("named", []).append(nm)
        for mth, pat in methods.items():
            runs = [D.load(O / pat.format(s=s, seed=seed)) for seed in SEEDS]
            runs = [r for r in runs if r is not None]
            scores[mth].append(np.mean([r["score"] for r in runs], 0)[idx])
    g = {k: np.array(v) for k, v in groups.items()}
    sc = {m: np.concatenate(v) for m, v in scores.items()}
    out = {"n_novel_open": int(len(g["hit"])), "share": {k: float(v.mean()) for k, v in g.items()}, "groups": {}}
    strata = {"all": np.ones_like(g["hit"]), "same-category case in top 5": g["hit"], "no same-category case": ~g["hit"],
              "top case same category": g["top1"], "context names the category": g["named"],
              "context does not name it": ~g["named"]}
    for name, msk in strata.items():
        row = {"n": int(msk.sum())}
        for mth, x in sc.items():
            row[mth] = float(100 * x[msk].mean()) if msk.any() else float("nan")
        if msk.sum() > 5:
            a, b = sc["RAFT+CCT + full memory"][msk], sc["RAFT + full memory"][msk]
            row["CCT - RAFT"] = float(100 * (a.mean() - b.mean()))
            row["CCT vs RAFT p"] = paired_p(a, b)
        out["groups"][name] = row
    return out


def main() -> None:
    D = Data()
    res = {"part1_training_only": part1(D), "part2_test_post_hoc": part2(D)}
    (O / "diag_retrieval.json").write_text(json.dumps(res, indent=1, default=float))
    p1, p2 = res["part1_training_only"], res["part2_test_post_hoc"]
    print("PART 1 (training images, leave-one-image-out, near-duplicates removed)")
    for k in ("n_images", "n_categories", "images_per_category", "queries_with_same_category_in_memory",
              "same_category_images_left_mean", "images_with_a_naming_turn", "turns_naming_their_category"):
        print(f"  {k}: {p1[k]}")
    for v, r in sorted(p1["image_retrieval"].items(), key=lambda x: -x[1]["top1_same"]):
        print(f"  image {v:<14} top-1 same {r['top1_same']:.3f}  top-5 any {r['top5_any_same']:.3f}")
    for k, r in p1["category_ranking"].items():
        print(f"  category {k:<42} top-1 {r['top1']:.3f}  top-5 {r['top5']:.3f}")
    print(f"PART 2 (test, post hoc): {p2['n_novel_open']} new-category open questions; shares {p2['share']}")
    for k, r in p2["groups"].items():
        print(f"  {k:<30} " + "  ".join(f"{m} {v:.1f}" if isinstance(v, float) and m != "CCT vs RAFT p" else f"{m} {v}"
                                         for m, v in r.items()))


if __name__ == "__main__":
    main()
