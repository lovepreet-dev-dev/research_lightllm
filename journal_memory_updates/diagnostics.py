"""Secondary retrospective analyses. No refitting or generated answers."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import score_official
from audit import CACHE, DATA, HASHES, OUT, ROOT, index, load, summarize
from replay import collect


def analyze():
    q = load_vqa_bench(DATA / "vqa/agri_llava_vqa_test_question.jsonl",
                       DATA / "vqa/agri_llava_vqa_test_answer.json")
    gold = index(q, "question_id")
    groups = defaultdict(list)
    strata = {}
    for fold in range(5):
        items = load(CACHE / f"items_fold{fold}.jsonl", "item_id")
        folder = ROOT / f"outputs/f14e/fold{fold}"
        methods = [folder / f"{stem}_s0_vqa_none.jsonl" for stem in ("base","seq")]
        methods.append(OUT / f"fold{fold}/candx_s0_vqa_full_candx.jsonl")
        scores = []
        for path in methods:
            predictions = load(path, "question_id", gold)
            scores.append(score_official(q, [predictions[k] for k in gold])[1])
        for item, before, after, candx in zip(q, *scores):
            role = items[item["image"]]["role"]
            metric = item["answer_type"].lower()
            for key, ref in (("base",before), ("candx",candx)):
                groups[f"{role}_{metric}_seq_minus_{key}"].append(dict(image=item["image"],
                    category=item["category"], metric=metric, before=ref["score"], after=after["score"]))
        pools = [load(OUT / f"fold{fold}/candx_s0_cand_{view}.jsonl", "item_id", items)
                 for view in ("seen","full")]
        for i in items:
            a,b = [[r["category"] for r in p[i]["pool"] if r["source"] == "memory"] for p in pools]
            strata[fold,i] = "same_list" if a == b else "same_first" if a[0] == b[0] else "changed_first"
    paired = defaultdict(list)
    counts = defaultdict(Counter)
    for r in collect():
        if r["model"] != "candx":
            continue
        if r["role"] == "seen" and r["metric"] == "naming":
            key = strata[r["fold"],r["image"]]
            counts[key]["appearances"] += 1
            counts[key]["prior_correct"] += r["before"]
            counts[key]["broken"] += int(r["before"] > r["after"])
            counts[key]["repaired"] += int(r["after"] > r["before"])
        use = r["after"] if r["rank"] == 1 else r["before"]
        paired[r["role"] + "_" + r["metric"]].append(dict(r, before=r["after"], after=use))
    if sum(c["broken"] for c in counts.values()) != 85:
        raise ValueError("Broken-case count changed")
    output = dict(sequential={k:summarize(v) for k,v in groups.items()}, strata=counts,
                  first_minus_all={k:summarize(v) for k,v in paired.items()}, inputs=HASHES)
    tmp = Path("results/diagnostics.tmp")
    tmp.write_text(json.dumps(output, indent=2)+"\n")
    tmp.replace(tmp.with_suffix(".json"))
    print(counts)


if __name__ == "__main__":
    analyze()
