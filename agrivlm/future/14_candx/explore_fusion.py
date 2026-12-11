"""Plan 14, EXPLORATORY (post hoc, seed-0 data that is already unblinded): can the student's candidate scores,
combined with the memory similarity, name a new disease better than the memory's top candidate alone?

Reads the existing ``<model>_cand_<memory>.jsonl`` files (one log-probability per candidate name, same image,
question and context as the greedy answer) and the candidate lists (with DINOv2 similarity) of the context files.
Nothing here is a pre-registered endpoint; any rule found here is fixed in a README addendum and then confirmed on
models that were not looked at (training seeds 1-2 and the other backbones).

  python future/14_candx/explore_fusion.py [--seed 0] [--root outputs/f14]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from agrivlm.monitor.differential import is_correct

C = Path("cache/f14")
W_GRID = [0, 0.5, 1, 2, 3, 5, 8, 12, 20, 50]


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else None


def load(root, s, model, mem, golds_of):
    """[(fold, item_id, role, correct[k], mean_lp[k], sum_lp[k], sim[k])] over the memory candidates."""
    cand = jl(Path(root) / s / f"{model}_cand_{mem}.jsonl")
    ctx = jl(C / "ctx" / f"items_{s}_{mem}_candx.jsonl")
    items = {r["item_id"]: r for r in jl(C / f"items_{s}.jsonl")}
    if cand is None or ctx is None:
        return []
    sims = {r["item_id"]: {c["name"]: c["sim"] for c in r["candidates"]} for r in ctx}
    out = []
    for r in cand:
        it = items[r["item_id"]]
        pool = [e for e in r["pool"] if e.get("source") == "memory"]
        if not pool:
            continue
        g = golds_of(it["category"])
        out.append((s, r["item_id"], it["role"],
                    np.array([is_correct(e["name"], g) for e in pool], bool),
                    np.array([e["sum_logprob"] / max(1, e["n_tokens"]) for e in pool]),
                    np.array([e["sum_logprob"] for e in pool]),
                    np.array([sims[r["item_id"]].get(e["name"], 0.0) for e in pool])))
    return out


def pick(rows, w, score="mean"):
    acc = []
    for _, _, _, ok, mlp, slp, sim in rows:
        lp = mlp if score == "mean" else slp
        acc.append(bool(ok[int(np.argmax(lp + w * sim))]))
    return np.array(acc, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="0")
    ap.add_argument("--root", default="outputs/f14")
    a = ap.parse_args()
    nm = json.loads((C / "names.json").read_text())
    gold = nm.get("gold", {})
    golds_of = lambda c: gold.get(c) or [c.replace("_", " ")]
    folds = [f"fold{k}" for k in range(5)]
    for model in ["candx", "candx0", "sft"]:
        for mem in ["full", "photo1"]:
            rows = [x for s in folds for x in load(a.root, s, f"{model}_s{a.seed}", mem, golds_of)]
            if not rows:
                continue
            for role in ["novel", "seen", "cal"]:
                R = [x for x in rows if x[2] == role]
                if not R:
                    continue
                top = np.array([float(x[3][0]) for x in R])          # memory order = first candidate
                rec5 = np.array([float(x[3].any()) for x in R])
                line = [f"{model:6s} {mem:6s} {role:5s} n {len(R):3d}  memory top-1 {100*top.mean():5.1f}  "
                        f"recall@5 {100*rec5.mean():5.1f}  model-only mean {100*pick(R, 0).mean():5.1f}  "
                        f"sum {100*pick(R, 0, 'sum').mean():5.1f}"]
                # w chosen on the calibration images (seen categories, never novel ones), all folds pooled
                cal = [x for x in rows if x[2] == "cal"]
                best = max(W_GRID, key=lambda w: (pick(cal, w).mean(), -w)) if cal else None
                if best is not None:
                    fz = pick(R, best)
                    d = fz - top
                    rng = np.random.default_rng(0)
                    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
                    line.append(f"  fused (w={best} from cal) {100*fz.mean():5.1f}  vs top-1 {100*d.mean():+5.1f} "
                                f"[{100*np.percentile(bs, 2.5):+.1f}, {100*np.percentile(bs, 97.5):+.1f}]")
                line.append("  by w: " + " ".join(f"{w}:{100*pick(R, w).mean():.1f}" for w in W_GRID))
                print("".join(line))


if __name__ == "__main__":
    main()
