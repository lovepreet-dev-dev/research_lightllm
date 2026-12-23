"""Stop before any training if the rebuilt candidate lists differ from the archived ones.

The archive keeps, for every evaluation photo, the ordered memory candidates of the seed-0 CanDx run
(outputs/f14/fold<k>/candx_s0_cand_{seen,photo1,full}.jsonl). It does not keep the reference cases, so those cannot be
compared; the report says so. Limits fixed in advance: first category equal for >= 99.5% and full order for >= 98%.
"""
import json

from common import CACHE, FOLDS, OLD, OUT, by_key, read_jsonl, write_text

FIRST_MIN, ORDER_MIN = 0.995, 0.98


def compare(old_pool: list[dict], new: list[dict]) -> tuple[bool, bool, bool]:
    """(same first category, same order of categories, same displayed names) for one photo."""
    old = [c for c in old_pool if c["source"] == "memory"]
    a, b = [c["category"] for c in old], [c["category"] for c in new]
    return a[:1] == b[:1], a == b, [c["name"] for c in old] == [c["name"] for c in new]


def main() -> None:
    report, bad = {}, []
    old_folds = json.loads((OLD / "folds.json").read_text())["folds"]
    new_folds = json.loads((OUT / "rebuild/folds.json").read_text())["folds"]
    if old_folds != new_folds:
        raise SystemExit("category folds differ from the archived folds")
    for k in FOLDS:
        for view in ("seen", "photo1", "full"):
            old = by_key(read_jsonl(OLD / f"fold{k}/candx_s0_cand_{view}.jsonl"), "item_id")
            new = by_key(read_jsonl(CACHE / f"ctx/items_fold{k}_{view}_candx.jsonl"), "item_id")
            if old.keys() != new.keys():
                raise SystemExit(f"fold {k}, {view}: different photos")
            hits = [compare(old[i]["pool"], new[i]["candidates"]) for i in old]
            first, order, names = (sum(h[j] for h in hits) / len(hits) for j in range(3))
            report[f"fold{k}/{view}"] = {"n": len(hits), "first": first, "order": order, "names": names}
            if first < FIRST_MIN or order < ORDER_MIN:
                bad.append(f"fold{k}/{view}")
    report["note"] = "reference cases of the archived run were not saved and cannot be compared"
    report["pass"] = not bad
    write_text(OUT / "rebuild/verify.json", json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if bad:
        raise SystemExit(f"rebuilt lists differ too much in {bad}; do not train, see verify.json")


if __name__ == "__main__":
    main()
