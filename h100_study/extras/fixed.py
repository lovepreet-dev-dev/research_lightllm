"""H: a single support set per fold, constructed without query labels."""
import json
from pathlib import Path

from build_contexts import load_memory
from common import CACHE, FOLDS, OUT, candidates_module, read_jsonl, write_jsonl, write_text


def support(held, train_by_cat):
    return {cat: sorted(train_by_cat[cat])[0] for cat in sorted(held) if train_by_cat.get(cat)}


def main():
    cand = candidates_module()
    memory, turns, _ = load_memory(cand)
    categories = {t["category"] for t in turns}
    stats = {}
    for k in FOLDS:
        held = set(json.loads((CACHE / f"heldout_fold{k}.json").read_text()))
        chosen = support(held, memory.train_by_cat)
        mask = memory.mask(categories - held, list(chosen.values()))
        items = read_jsonl(CACHE / f"items_fold{k}.jsonl")
        queries = [{key: r[key] for key in ("item_id", "image_path", "question")} for r in items]
        rows = [{"item_id": q["item_id"], **cand.public(memory.candx(q["image_path"], q["question"], mask))}
                for q in queries]
        raw = memory.raw(queries, "item_id", mask)
        for src, data in (("raw", raw), ("candx", rows)):
            write_jsonl(CACHE / f"ctx/items_fold{k}_fixed1_{src}.jsonl", data)
        write_text(CACHE / f"support_fold{k}.json", json.dumps({c: Path(p).name for c, p in chosen.items()}))
        new = [r for r in items if r["role"] == "novel" and r["split"] == "test"]
        stats[k] = dict(missing_classes=len(held - chosen.keys()), support=len(chosen), new_test=len(new),
                        available=sum(r["category"] in chosen and
                                      not memory.is_dup(r["image_path"], chosen[r["category"]]) for r in new))
    write_text(OUT / "rebuild/support.json", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
