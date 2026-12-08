"""Plan 13, step 0 (exploration, fixed before looking at any novelty result): where does the student's
token confidence fail to flag unseen categories, and does a visual memory of the training images do better?

GPU stage (``--stage embed``): L2-normalised image embeddings of every VQA-Bench train/test image from
  * CLIP ViT-L/14 (the plan-12 retriever),
  * the student's own vision tower (InternVL3-1B: InternViT CLS token, mean patch token) and its projector
    output averaged over image tokens (the features the language model actually sees). The student's vision
    tower is frozen during fine-tuning, so these are also the fine-tuned students' features.
CPU stage (``--stage analyse``): for held-out splits 0/1/2 (memory = training images of seen categories only)
  * novelty AUROC of the max / top-3 cosine similarity, image level and question level,
  * the same AUROC for the student's type-aware token confidence (paper-1 baseline), per seed,
  * retrieval precision (top-1 memory image has the query's category) on seen images,
  * claim consistency on identification questions: similarity of the query image to memory images of the
    category the student's answer names, minus its similarity to the nearest memory image,
  * RAG / RAFT scores of plan 12 (RAFT: the two seeds that finished).
Writes one JSON report; nothing here is used to tune a reported test number.
"""
import argparse
import os
import json
import re
import string
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("~/data/agri_llava").expanduser()
ID_RE = re.compile(r"(name of|scientific name|what (disease|diseases|insect|insects|pest|pests)\b|name the organism|is the insect in the picture called|what is the insect in the picture\?)", re.I)


def vqa_sets():
    from agrivlm.data import build_train_pairs, load_vqa_bench
    train = build_train_pairs(ROOT, ("vqa",))
    test = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    for r in test:
        r["image_path"] = str(ROOT / "vqa/images" / r["image"])
    paths = sorted({p["image_path"] for p in train} | {r["image_path"] for r in test})
    return train, test, paths


@torch.no_grad()
def embed_clip(paths, dev, bs=32, dtype=torch.float16):
    from transformers import AutoModel, AutoProcessor

    from agrivlm.vlm import load_image
    m = AutoModel.from_pretrained("openai/clip-vit-large-patch14", dtype=dtype).to(dev).eval()
    p = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
    out = []
    for i in range(0, len(paths), bs):
        x = p(images=[load_image(q) for q in paths[i: i + bs]], return_tensors="pt").to(dev)
        e = m.get_image_features(**x)
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_internvl(paths, dev, bs=16, dtype=torch.bfloat16):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from agrivlm.vlm import load_image
    name = "OpenGVLab/InternVL3-1B-hf"
    m = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(dev).eval()
    proc = AutoProcessor.from_pretrained(name)
    core = m.model if hasattr(m, "model") else m
    cls, mean, proj = [], [], []
    for i in range(0, len(paths), bs):
        ims = [load_image(q) for q in paths[i: i + bs]]
        pv = proc.image_processor(images=ims, crop_to_patches=False, return_tensors="pt")["pixel_values"]
        pv = pv.to(dev, dtype)
        h = core.vision_tower(pixel_values=pv).last_hidden_state.float()          # B, 1 + patches, D
        cls.append(h[:, 0]); mean.append(h[:, 1:].mean(1))
        try:
            f = core.get_image_features(pixel_values=pv)
            f = getattr(f, "pooler_output", f)
            f = torch.stack(list(f)) if isinstance(f, (list, tuple)) else f
            proj.append(f.float().reshape(len(ims), -1, f.shape[-1]).mean(1))
        except Exception as e:  # noqa: BLE001 — exploration: report and continue without this view
            print("projector features unavailable:", repr(e)[:300], flush=True)
            proj = None
        if i == 0:
            print("internvl shapes", tuple(pv.shape), tuple(h.shape), None if proj is None else tuple(proj[0].shape), flush=True)
    nz = lambda xs: torch.nn.functional.normalize(torch.cat(xs), dim=-1).cpu().numpy()  # noqa: E731
    out = {"ivit_cls": nz(cls), "ivit_mean": nz(mean)}
    if proj:
        out["ivl_proj"] = nz(proj)
    return out


@torch.no_grad()
def embed_dinov2(paths, dev, name, bs=16, dtype=torch.float32):
    """DINOv2 (self-supervised ViT, strong for k-NN retrieval): CLS token and mean patch token, L2-normalised."""
    from transformers import AutoImageProcessor, AutoModel

    from agrivlm.vlm import load_image
    m = AutoModel.from_pretrained(name, dtype=dtype).to(dev).eval()
    p = AutoImageProcessor.from_pretrained(name)
    cls, mean = [], []
    for i in range(0, len(paths), bs):
        x = p(images=[load_image(q) for q in paths[i: i + bs]], return_tensors="pt").to(dev)
        h = m(pixel_values=x["pixel_values"].to(dtype)).last_hidden_state.float()
        cls.append(h[:, 0]); mean.append(h[:, 1:].mean(1))
    nz = lambda xs: torch.nn.functional.normalize(torch.cat(xs), dim=-1).cpu().numpy()  # noqa: E731
    return nz(cls), nz(mean)


def norm_text(s: str) -> list[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return [w for w in s.split() if w not in {"a", "an", "the", "of", "in", "on"}]


def f1(a: str, b: str) -> float:
    x, y = norm_text(a), norm_text(b)
    if not x or not y:
        return 0.0
    common = sum(min(x.count(w), y.count(w)) for w in set(x))
    if common == 0:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


def analyse(emb_path: str, out_path: str) -> None:
    sys.path.insert(0, "scripts")
    from escalation import confidences
    from paper_numbers import Runs

    from agrivlm.data import category_from_image
    from agrivlm.eval.agri_vqa import load_predictions
    from agrivlm.eval.selective import auroc
    train, test, paths = vqa_sets()
    z = np.load(emb_path, allow_pickle=True)
    idx = {p: i for i, p in enumerate(z["paths"].tolist())}
    views = {k: z[k] for k in z.files if k != "paths"}
    tr_imgs = sorted({p["image_path"] for p in train})
    tr_cat = np.array([category_from_image(Path(p).name) for p in tr_imgs])
    te_imgs = sorted({r["image_path"] for r in test})
    te_cat = np.array([category_from_image(Path(p).name) for p in te_imgs])
    q_img = np.array([te_imgs.index(r["image_path"]) for r in test])
    types = [r["answer_type"] for r in test]
    is_id = np.array([bool(ID_RE.search(r["question"])) for r in test])
    names = defaultdict(set)
    for p in train:
        if ID_RE.search(p["question"]):
            names[p["category"]].add(p["answer"].strip())
    R = Runs(test)
    rep = {"n_test_images": len(te_imgs), "n_train_images": len(tr_imgs), "n_id_questions": int(is_id.sum()),
           "categories_with_id_names": len(names), "views": list(views), "splits": {}}
    # full-memory retrieval precision (every category in memory): would an expert-labelled example be found?
    rep["full_memory_top1_same_category"] = {}
    for v, X in views.items():
        S = X[[idx[p] for p in te_imgs]] @ X[[idx[p] for p in tr_imgs]].T
        rep["full_memory_top1_same_category"][v] = float((tr_cat[S.argmax(1)] == te_cat).mean())
    pred_dirs = {0: "outputs/e4b", 1: "outputs/f09/split1", 2: "outputs/f09/split2"}
    for split, pdir in pred_dirs.items():
        held = set(json.loads((ROOT / f"heldout_categories_split{split}.json").read_text()))
        mem = np.array([c not in held for c in tr_cat])
        nov_i = np.array([c in held for c in te_cat]); nov_q = nov_i[q_img]
        sr = {"n_novel_images": int(nov_i.sum()), "n_novel_questions": int(nov_q.sum()), "visual": {}, "token_conf": {}, "claim": {}}
        sims = {}
        for v, X in views.items():
            S = X[[idx[p] for p in te_imgs]] @ X[[idx[p] for p in tr_imgs]][mem].T
            sims[v] = S
            top = S.max(1); k3 = np.sort(S, 1)[:, -3:].mean(1)
            seen = ~nov_i
            sr["visual"][v] = {
                "auroc_img_max": auroc(-top, nov_i), "auroc_img_top3": auroc(-k3, nov_i),
                "auroc_q_max": auroc(-top[q_img], nov_q),
                "seen_top1_same_category": float((tr_cat[mem][S.argmax(1)][seen] == te_cat[seen]).mean()),
                "maxsim_seen_mean": float(top[seen].mean()), "maxsim_novel_mean": float(top[nov_i].mean())}
        for fam in ("sft", "gkd_rkl_cb"):
            runs = R.load(f"{pdir}/{fam}_s[0-9].jsonl")
            au, err_au, cl = [], [], defaultdict(list)
            for run in runs:
                c = confidences(run["pred"], types)["type_aware"]
                au.append(auroc(1 - c, nov_q))
                err_au.append(auroc(1 - c, run["score"] < 0.5))
                # claim consistency on identification questions
                ans = [p["answer"] for p in run["pred"]]
                for v, S in sims.items():
                    mcat = tr_cat[mem]
                    cons, lab_n, lab_e = [], [], []
                    for qi in np.where(is_id)[0]:
                        claimed = {c for c in set(mcat) if any(f1(ans[qi], n) >= 0.5 for n in names.get(c, ()))}
                        row = S[q_img[qi]]
                        s_claim = max((row[mcat == c].max() for c in claimed), default=-1.0)
                        cons.append(s_claim - row.max())
                        lab_n.append(nov_q[qi]); lab_e.append(run["score"][qi] < 0.5)
                    cons, lab_n, lab_e = map(np.array, (cons, lab_n, lab_e))
                    tokc = c[is_id]
                    cl[v].append({"auroc_novel_claim": auroc(-cons, lab_n) if 0 < lab_n.sum() < lab_n.size else None,
                                  "auroc_novel_maxsim": auroc(-row_max(S, q_img[is_id]), lab_n) if 0 < lab_n.sum() < lab_n.size else None,
                                  "auroc_novel_tokconf": auroc(1 - tokc, lab_n) if 0 < lab_n.sum() < lab_n.size else None,
                                  "auroc_error_claim": auroc(-cons, lab_e) if 0 < lab_e.sum() < lab_e.size else None,
                                  "auroc_error_tokconf": auroc(1 - tokc, lab_e) if 0 < lab_e.sum() < lab_e.size else None,
                                  "frac_unsupported_claims": float((cons <= -1).mean()), "n": int(lab_n.size),
                                  "n_novel": int(lab_n.sum()), "n_error": int(lab_e.sum())})
            sr["token_conf"][fam] = {"auroc_q_novel": au, "auroc_q_error": err_au}
            sr["claim"][fam] = {v: x for v, x in cl.items()}
        rep["splits"][str(split)] = sr
        print(f"split {split}: novel images {sr['n_novel_images']} / questions {sr['n_novel_questions']}", flush=True)
        for v, r in sr["visual"].items():
            print(f"  {v:<10} img AUROC max {r['auroc_img_max']:.3f} top3 {r['auroc_img_top3']:.3f}  q AUROC {r['auroc_q_max']:.3f}"
                  f"  seen top1 same-cat {r['seen_top1_same_category']:.2f}", flush=True)
        for fam, r in sr["token_conf"].items():
            print(f"  tokconf {fam:<11} novel AUROC {np.round(r['auroc_q_novel'], 3)}  error AUROC {np.round(r['auroc_q_error'], 3)}", flush=True)
    # plan-12 RAG / RAFT (VQA-Bench test, official scorer)
    rag = {}
    sets = {"zs1b": (["outputs/e1/zs_internvl3_1b.jsonl"], ["outputs/f12/zs1b_rag.jsonl"]),
            "sft": (["outputs/e4/sft_s0.jsonl", "outputs/f06/sft_s1.jsonl", "outputs/f06/sft_s2.jsonl"], [f"outputs/f12/sft_s{s}_rag.jsonl" for s in range(3)]),
            "ours": (["outputs/e4c/gkd_rkl_cb_s0.jsonl", "outputs/f06/ours_s1.jsonl", "outputs/f06/ours_s2.jsonl"], [f"outputs/f12/ours_s{s}_rag.jsonl" for s in range(3)]),
            "raft2": ([f"outputs/f12/raft_s{s}_norag.jsonl" for s in range(2)], [f"outputs/f12/raft_s{s}_rag.jsonl" for s in range(2)]),
            "zs7b": (["outputs/e1/zs_qwen25vl_7b.jsonl"], ["outputs/f12/zs7b_rag.jsonl"]),
            "teacher": (["outputs/e2/teacher.jsonl"], ["outputs/f12/teacher_rag.jsonl"])}
    for k, (f0, f1s) in sets.items():
        try:
            m0 = R.metrics([x for f in f0 for x in R.load(f)]); m1 = R.metrics([x for f in f1s for x in R.load(f)])
        except FileNotFoundError as e:
            rag[k] = f"missing {e}"; continue
        rag[k] = {"none": [float(np.mean(m0["closed"])), float(np.mean(m0["open"]))],
                  "rag": [float(np.mean(m1["closed"])), float(np.mean(m1["open"]))], "seeds": m1["n"]}
        print(f"  RAG {k:<8} none {rag[k]['none'][0]:.1f}/{rag[k]['none'][1]:.1f}  rag {rag[k]['rag'][0]:.1f}/{rag[k]['rag'][1]:.1f}", flush=True)
    rep["rag"] = rag
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(rep, indent=1, default=float))


def row_max(S: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return S[rows].max(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["embed", "extra", "analyse"], required=True)
    ap.add_argument("--emb", default="cache/f13/emb_vqa.npz")
    ap.add_argument("--out", default="outputs/f13/explore.json")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: cpuq fallback when no MIG slice is free")
    a = ap.parse_args()
    if a.stage == "embed":
        if a.device == "cuda":
            from agrivlm.vlm import claim_gpu
            dev, d16, b16 = claim_gpu(), torch.float16, torch.bfloat16
        else:
            torch.set_num_threads(int(os.environ.get("NCPUS", "2")))
            dev, d16, b16 = torch.device("cpu"), torch.float32, torch.float32
        _, _, paths = vqa_sets()
        if a.limit:
            paths = paths[: a.limit]
        views = {"clip": embed_clip(paths, dev, dtype=d16)}
        views.update(embed_internvl(paths, dev, dtype=b16))
        Path(a.emb).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.emb, paths=np.array(paths), **views)
        print({k: v.shape for k, v in views.items()}, flush=True)
    elif a.stage == "extra":   # add DINOv2 views to an existing embedding file (same image order)
        torch.set_num_threads(int(os.environ.get("NCPUS", "2")))
        z = dict(np.load(a.emb, allow_pickle=True))
        paths = z["paths"].tolist()[: a.limit] if a.limit else z["paths"].tolist()
        for tag, name in (("dinov2_b", "facebook/dinov2-base"), ("dinov2_l", "facebook/dinov2-large")):
            c, m = embed_dinov2(paths, torch.device("cpu"), name)
            z[f"{tag}_cls"], z[f"{tag}_mean"] = c, m
            print(tag, c.shape, flush=True)
        if not a.limit:
            np.savez(a.emb + ".tmp.npz", **z)
            os.replace(a.emb + ".tmp.npz", a.emb)
    else:
        analyse(a.emb, a.out)


if __name__ == "__main__":
    main()
