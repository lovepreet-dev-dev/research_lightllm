"""Offline whole-prompt switching using saved branch predictions and retrieval ranks."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit import CACHE, DATA, OUT, load, index, summarize
from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import score_official
from agrivlm.monitor.differential import is_correct


def first_added(pool, added):
    ranked = [c["category"] for c in pool if c["source"] == "memory"]
    if len(ranked) != 5 or len(set(ranked)) != 5:
        raise ValueError("Invalid rank list")
    return next((k for k, c in enumerate(ranked, 1) if c in added), 6)


def collect():
    questions = load_vqa_bench(DATA / "vqa/agri_llava_vqa_test_question.jsonl",
                               DATA / "vqa/agri_llava_vqa_test_answer.json")
    gold = json.loads((CACHE / "names.json").read_text())["gold"]
    qmap = index(questions, "question_id")
    folds = json.loads((OUT / "folds.json").read_text())["folds"]
    for fold, added in enumerate(folds):
        folder = OUT / f"fold{fold}"
        items = load(CACHE / f"items_fold{fold}.jsonl", "item_id")
        pool = load(folder / "candx_s0_cand_full.jsonl", "item_id", items)
        rank = {i:first_added(row["pool"], added) for i, row in pool.items()}
        for model in ("candx", "candx0"):
            for seed in range(3):
                stem = f"{model}_s{seed}"
                naming, qa = [], []
                for view in ("seen", "full"):
                    rows = load(folder / f"{stem}_items_{view}_candx.jsonl", "item_id", items)
                    naming.append({key: int(is_correct(r["answer"], gold[r["category"]])) for key,r in rows.items()})
                    preds = load(folder / f"{stem}_vqa_{view}_candx.jsonl", "question_id", qmap)
                    qa.append(score_official(questions, [preds[q] for q in qmap])[1])
                for key, item in items.items():
                    if item["split"] == "test":
                        yield dict(image=key, category=item["category"], role=item["role"], metric="naming",
                                   before=naming[0][key], after=naming[1][key], seed=seed, model=model,
                                   rank=rank[key], fold=fold)
                for item, a, b in zip(questions, *qa):
                    if item["answer_type"] == "OPEN":
                        key = item["image"]
                        yield dict(image=key, category=item["category"], role=items[key]["role"], metric="open",
                                   before=a["score"], after=b["score"], seed=seed, model=model,
                                   rank=rank[key], fold=fold)


def report():
    groups = defaultdict(list)
    for r in collect():
        groups["_".join([r["model"], r["role"], r["metric"]])].append(r)
    results = {}
    for key, rows in groups.items():
        if len(rows) != (97 if key.endswith("naming") else 223) * (12 if "seen" in key else 3):
            raise ValueError(key)
        output = {}
        for k in (0, 1, 3, 5, 6):
            gated = [dict(r, after=r["after"] if r["rank"] <= k else r["before"]) for r in rows]
            stats = summarize(gated)
            stats["by_seed"] = [round(100*np.mean([r["after"] for r in gated if r["seed"] == s]), 3)
                                for s in range(3)]
            stats["expanded_count"] = sum(r["rank"] <= k for r in rows)
            output[str(k)] = stats
        results[key] = output
        print(key, [round(s["after"],2) for s in output.values()])
    tmp = Path("results/replay.tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(tmp.with_suffix(".json"))


if __name__ == "__main__":
    report()
