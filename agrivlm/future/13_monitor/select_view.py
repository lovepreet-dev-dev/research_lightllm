"""Plan 13: choose the case-memory image view and k on TRAINING images only (no test data).

Inner leave-categories-out simulation: the 102 training categories are split into 5 random folds (seed 13). For
fold f, the memory holds the training images of the other folds' categories; queries are the training images of
fold f (novel) and every other training image (seen; its own image and its near-duplicates, CLIP cosine >= 0.95,
left out of the memory). Score = familiarity
(mean of the top-k cosine similarities). Selection: highest mean AUROC over the folds; ties (< 0.005) go to the
student's own vision tower (no extra encoder on the device). Also reports leave-one-image-out retrieval precision
(the nearest other training image has the same category). Writes outputs/f13/view.json.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explore import vqa_sets  # noqa: E402

from agrivlm.data import category_from_image  # noqa: E402
from agrivlm.eval.selective import auroc  # noqa: E402

OWN = ("ivit_cls", "ivit_mean", "ivl_proj")


def main(emb: str = "cache/f13/emb_vqa.npz", out: str = "outputs/f13/view.json") -> None:
    train, _, _ = vqa_sets()
    imgs = sorted({p["image_path"] for p in train})
    cat = np.array([category_from_image(Path(p).name) for p in imgs])
    cats = sorted(set(cat))
    rnd = random.Random(13); rnd.shuffle(cats)
    folds = [set(cats[i::5]) for i in range(5)]
    z = np.load(emb, allow_pickle=True)
    idx = {p: i for i, p in enumerate(z["paths"].tolist())}
    C = z["clip"][[idx[p] for p in imgs]].astype(np.float64)
    dup = (C @ C.T) >= 0.95            # the image itself and its near-duplicates never vouch for it (plan-12 rule)
    res = {}
    for v in [k for k in z.files if k != "paths"]:
        X = z[v][[idx[p] for p in imgs]].astype(np.float64)
        S = X @ X.T
        S[dup] = -np.inf
        prec = float((cat[S.argmax(1)] == cat).mean())
        for k in (1, 3):
            aucs = []
            for f in folds:
                novel = np.isin(cat, list(f))
                Sm = S[:, ~novel]
                fam = -np.sort(-Sm, 1)[:, :k].mean(1)
                aucs.append(auroc(-fam, novel))
            res[f"{v}@k{k}"] = {"view": v, "k": k, "inner_auroc_mean": float(np.mean(aucs)),
                                "inner_auroc_folds": [float(a) for a in aucs], "loo_top1_same_category": prec}
            print(f"{v:<10} k={k}  inner AUROC {np.mean(aucs):.3f} {np.round(aucs, 3)}  LOO top-1 same category {prec:.3f}")
    best = max(res.values(), key=lambda r: r["inner_auroc_mean"])
    own = [r for r in res.values() if r["view"] in OWN and best["inner_auroc_mean"] - r["inner_auroc_mean"] < 0.005]
    choice = max(own, key=lambda r: r["inner_auroc_mean"]) if own else best
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"chosen": choice, "all": res}, indent=1))
    print("chosen:", choice["view"], "k =", choice["k"])


if __name__ == "__main__":
    main(*sys.argv[1:])
