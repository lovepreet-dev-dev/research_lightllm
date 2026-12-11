"""Plan 14, Addendum D (exploratory probe, no training): can a VLM that SEES the stored reference photos pick the right
candidate for a new-disease photo better than the memory's top-1 (DINOv2 nearest category)?

For every new-disease photo of folds 0-4 (`full` memory, the same 5 candidates as CanDx), the prompt shows the query
photo and, for each candidate category, its most similar stored photo (resized to 448 x 448, one tile), and asks for the
letter of the matching diagnosis; letter probabilities come from one forward pass (``vlm.mcq_letter_probs``).
Variants: photos + names (similarity order | shuffled order), names only (shuffled), photos only (shuffled).
Zero-shot models: Qwen2.5-VL-7B, Qwen2.5-VL-3B, InternVL3-2B, InternVL3-1B. Also a POST HOC combination of the VLM's
log-probability with the memory similarity (weight fitted on the other folds; cross-fitting).
Writes outputs/f14_probe/<model>__<variant>.jsonl and summary.json; prints the table.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from paper_numbers import fmt_p, paired_p  # noqa: E402

ROOT = Path("~/data/agri_llava").expanduser()
LET = "ABCDE"
MODELS = {"qwen7b": "Qwen/Qwen2.5-VL-7B-Instruct", "qwen3b": "Qwen/Qwen2.5-VL-3B-Instruct",
          "ivl2b": "OpenGVLab/InternVL3-2B-hf", "ivl1b": "OpenGVLab/InternVL3-1B-hf"}
VARIANTS = ("photos_names_simorder", "photos_names_shuffled", "names_only_shuffled", "photos_only_shuffled")


def prompt(names: list[str], variant: str) -> str:
    n = len(names)
    if variant.startswith("names_only"):
        head = "The image is a photo of a crop pest or plant disease. Possible diagnoses:\n"
        opts = "".join(f"{LET[i]}. {names[i]}\n" for i in range(n))
        ask = "Which diagnosis matches the photo? Answer with the letter only."
    elif variant.startswith("photos_only"):
        head = (f"Image 1 is a new photo of a crop pest or plant disease. Images 2 to {n + 1} are reference photos, "
                f"each of a different pest or disease:\n")
        opts = "".join(f"{LET[i]}. reference photo {LET[i]} (image {i + 2})\n" for i in range(n))
        ask = "Which reference photo shows the same pest or disease as image 1? Answer with the letter only."
    else:
        head = (f"Image 1 is a new photo of a crop pest or plant disease. Images 2 to {n + 1} are stored reference "
                f"photos of {n} possible diagnoses:\n")
        opts = "".join(f"{LET[i]}. {names[i]} (image {i + 2})\n" for i in range(n))
        ask = "Which diagnosis shows the same pest or disease as image 1? Answer with the letter only."
    return head + opts + ask


def build_items(cache: Path, emb: str, view: str) -> list[dict]:
    """New-disease photos of every fold with their 5 candidates (as in CanDx) and each candidate's best stored photo."""
    import candidates as cd
    from agrivlm.data import build_train_pairs, load_vqa_bench
    turns = build_train_pairs(ROOT, ("vqa",))
    test = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    z = np.load(emb, allow_pickle=True)
    I = dict(zip(z["paths"].tolist(), z[view].astype(np.float32)))
    C = dict(zip(z["paths"].tolist(), z["clip"].astype(np.float32)))
    M = cd.Memory(turns, [str(ROOT / "vqa/images" / r["image"]) for r in test], I, C, {})
    mask = M.mask(None)
    out, agree = [], []
    for k in range(5):
        ctx = {r["item_id"]: r for r in map(json.loads, open(cache / "ctx" / f"items_fold{k}_full_candx.jsonl"))}
        for r in map(json.loads, open(cache / f"items_fold{k}.jsonl")):
            if r["role"] != "novel":
                continue
            ranked = cd.rank_photos(M.pos[r["image_path"]], mask, M.S, M.ND)
            cands = ctx[r["item_id"]]["candidates"]
            agree.append([c for c, _ in cd.rank_categories(ranked, M.cat)] == [c["category"] for c in cands])
            best = {}
            for j, s in ranked:
                c = M.cat[j]
                if c not in best:
                    best[c] = (M.paths[j], s)
            out.append({"fold": k, "item_id": r["item_id"], "image_path": r["image_path"], "category": r["category"],
                        "cands": [{"category": c["category"], "name": c["name"], "sim": c["sim"],
                                   "ref": best[c["category"]][0]} for c in cands]})
    print(f"{len(out)} new-disease photos; candidate lists identical to CanDx's: {100 * np.mean(agree):.1f}%", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/f14")
    ap.add_argument("--emb", default="cache/f13/emb_vqa.npz")
    ap.add_argument("--view", default="dinov2_l_cls")
    ap.add_argument("--out", default="outputs/f14_probe")
    ap.add_argument("--models", default="ivl1b,ivl2b,qwen3b,qwen7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from agrivlm.vlm import claim_gpu, load_image, load_vlm, mcq_letter_probs
    claim_gpu()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)   # noqa: E702
    items = build_items(Path(a.cache), a.emb, a.view)
    if a.limit:
        items = items[: a.limit]
    for it in items:   # one fixed shuffle per photo, shared by every model and variant
        perm = list(range(len(it["cands"])))
        random.Random(f"{it['item_id']}").shuffle(perm)
        it["perm"] = perm
    for mk in a.models.split(","):
        todo = [v for v in VARIANTS if not (out / f"{mk}__{v}.jsonl").exists()]
        if not todo:
            continue
        vlm = load_vlm(MODELS[mk], device="cuda", dtype=torch.bfloat16)
        for v in todo:
            rows = []
            for s in range(0, len(items), a.batch_size):
                b = items[s: s + a.batch_size]
                prompts, ims, orders = [], [], []
                for it in b:
                    order = list(range(len(it["cands"]))) if v.endswith("simorder") else it["perm"]
                    cs = [it["cands"][i] for i in order]
                    q = load_image(it["image_path"])
                    refs = [] if v.startswith("names_only") else [load_image(c["ref"]).resize((448, 448)) for c in cs]
                    prompts.append(prompt([c["name"] for c in cs], v))
                    ims.append([q] + refs)
                    orders.append(order)
                P = mcq_letter_probs(vlm, prompts, ims, LET[: len(b[0]["cands"])])
                for it, order, p in zip(b, orders, P.tolist()):
                    probs = [0.0] * len(order)
                    for pos, i in enumerate(order):
                        probs[i] = p[pos]          # back to similarity order
                    rows.append({"item_id": it["item_id"], "fold": it["fold"], "probs": [round(x, 5) for x in probs]})
            (out / f"{mk}__{v}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"{mk} {v}: done ({len(rows)})", flush=True)
        del vlm
        torch.cuda.empty_cache()
    summarize(items, out, a.models.split(","))


def summarize(items: list[dict], out: Path, models: list[str]) -> None:
    truth = np.array([[c["category"] == it["category"] for c in it["cands"]] for it in items], dtype=float)
    sims = np.array([[c["sim"] for c in it["cands"]] for it in items])
    folds = np.array([it["fold"] for it in items])
    top1 = truth[:, 0]
    S = {"n": len(items), "memory_top1": 100 * top1.mean(), "recall5": 100 * truth.max(1).mean(), "rows": {}}
    print(f"\nn {len(items)}  memory top-1 {S['memory_top1']:.1f}  recall@5 {S['recall5']:.1f}")
    for mk in models:
        for v in VARIANTS:
            f = out / f"{mk}__{v}.jsonl"
            if not f.exists():
                continue
            pr = {r["item_id"]: r["probs"] for r in map(json.loads, open(f))}
            P = np.array([pr[it["item_id"]] for it in items])
            pick = truth[np.arange(len(items)), P.argmax(1)]
            # POST HOC: log p + w * sim, w chosen on the other folds from a grid (cross-fitting)
            comb = np.zeros(len(items))
            grid = np.array([0, 1, 2, 5, 10, 20, 50, 100])
            for k in np.unique(folds):
                tr = folds != k
                accs = [truth[tr][np.arange(tr.sum()), (np.log(P[tr] + 1e-9) + w * sims[tr]).argmax(1)].mean() for w in grid]
                w = grid[int(np.argmax(accs))]
                te = folds == k
                comb[te] = truth[te][np.arange(te.sum()), (np.log(P[te] + 1e-9) + w * sims[te]).argmax(1)]
            r = {"vlm_top1": 100 * pick.mean(), "picks_memory_top1": 100 * float((P.argmax(1) == 0).mean()),
                 "vs_memory_p": paired_p(pick, top1), "combined_post_hoc": 100 * comb.mean(),
                 "combined_vs_memory_p": paired_p(comb, top1)}
            S["rows"][f"{mk}__{v}"] = r
            print(f"  {mk:<7} {v:<22} VLM {r['vlm_top1']:5.1f} (p vs memory {fmt_p(r['vs_memory_p'])}; picks the "
                  f"memory's first {r['picks_memory_top1']:4.1f}%)   + similarity (post hoc) {r['combined_post_hoc']:5.1f} "
                  f"(p {fmt_p(r['combined_vs_memory_p'])})")
    (out / "summary.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
