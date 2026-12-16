"""Audit name scoring against the exact retrieved category on official test photos."""
import json
from collections import Counter
from pathlib import Path

from agrivlm.monitor.differential import is_correct
from audit import CACHE, DATA, OUT, ROOT, load, normalize, summarize
from agrivlm.cct import category_names
from agrivlm.data import build_train_pairs
from prepare import encode, group


def main():
    gold = json.loads((CACHE / "names.json").read_text())["gold"]
    names = category_names(build_train_pairs(DATA, ("vqa",)))
    aliases = {}
    for c, answers in names.items():
        for a in answers:
            aliases.setdefault(normalize(a),set()).add(c)
    def strict(answer, category):
        return int(aliases.get(normalize(answer),set()) == {category})

    items = {}
    paired = []
    overlaps = Counter()
    by_fold = {}
    for fold in range(5):
        idx = load(CACHE / f"items_fold{fold}.jsonl", "item_id")
        folder = OUT / f"fold{fold}"
        seq = load(ROOT / f"outputs/f14e/fold{fold}/seq_s0_items_none.jsonl", "item_id", idx)
        old, expanded = [load(folder / f"candx_s0_cand_{v}.jsonl", "item_id", idx) for v in ("seen","full")]
        models = [load(folder / f"candx_s{s}_items_full_candx.jsonl", "item_id", idx) for s in range(3)]
        by_fold[fold] = Counter()
        for key, row in idx.items():
            if row["role"] != "novel":
                continue
            if key in items:
                raise ValueError("Duplicate novel assignment")
            items[key] = row
            by_fold[fold][row["split"]] += 1
            if row["split"] != "test":
                continue
            cat = row["category"]
            a,b = [next(c for c in p[key]["pool"] if c["source"] == "memory") for p in (old,expanded)]
            if a["category"] == cat:
                raise ValueError("Added category present before expansion")
            exact = int(b["category"] == cat)
            loose = int(is_correct(b["name"], gold[cat]))
            overlaps[f"category_{exact}_name_{loose}"] += 1
            for seed, model in enumerate(models):
                paired.append(dict(image=key, category=cat, metric="naming", seed=seed,
                                   old=int(is_correct(a["name"],gold[cat])), exact=exact, loose=loose,
                                   retrieval=strict(b["name"],cat), seq=strict(seq[key]["answer"],cat),
                                   candx=strict(model[key]["answer"],cat)))
    if len(paired) != 291 or len(items) != 482:
        raise ValueError("Incomplete test data")
    rows = []
    for key in sorted(items):
        pixel, h, _ = encode((DATA / "vqa/images" / key).read_bytes())
        rows.append(dict(image=key, pixel=pixel, hash=h, source=None, split=items[key]["split"]))
    labels, flags = group(rows)
    train = {i for i,r in zip(labels,rows) if r["split"] == "train"}
    cross = {r["image"] for i,r in zip(labels,rows) if i in train and r["split"] == "test"}
    def compare(a,b,subset):
        return summarize([dict(r,before=r[a],after=r[b]) for r in subset])
    out = dict(by_fold=by_fold, category_vs_name=overlaps, old_name_hits=sum(r["old"] for r in paired if not r["seed"]),
               unique_alias_memory_minus_candx=compare("candx","retrieval",paired),
               unique_alias_seq_minus_candx=compare("candx","seq",[r for r in paired if not r["seed"]]),
               near_edges=len(flags), near_test_count=len(cross),
               filtered_alias_memory_minus_candx=compare("candx","retrieval",[r for r in paired if r["image"] not in cross]))
    tmp = Path("results/specificity.tmp")
    tmp.write_text(json.dumps(out,indent=2)+"\n")
    tmp.replace(tmp.with_suffix(".json"))
    print(out)


if __name__ == "__main__":
    main()
