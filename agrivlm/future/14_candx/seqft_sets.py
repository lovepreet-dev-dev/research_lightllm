"""Plan 14, Addendum E: category lists for "fine-tune on the new diseases only".

Writes cache/f14e/onlynew_fold<k>.json = every VQA-Bench training category EXCEPT the fold's held-out (new) ones, so
that ``train.py --exclude-categories cache/f14e/onlynew_fold<k>.json`` keeps exactly the new categories' training
turns (validation images excluded, as in the plan-08 recipe). Prints the turn counts.

  python future/14_candx/seqft_sets.py [--data ~/data/agri_llava]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from agrivlm.data import build_train_pairs


def only_new_exclusions(all_categories, heldout) -> list[str]:
    """Categories to exclude so that only the held-out ones remain (sorted, held-out never excluded)."""
    held = set(heldout)
    return sorted(c for c in set(all_categories) if c not in held)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data/agri_llava")
    ap.add_argument("--cache", default="cache/f14")
    ap.add_argument("--out", default="cache/f14e")
    a = ap.parse_args()
    pairs = build_train_pairs(a.data, ["vqa"], None, 1.0, True)
    per_cat = Counter(p["category"] for p in pairs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        held = json.loads((Path(a.cache) / f"heldout_fold{k}.json").read_text())
        excl = only_new_exclusions(per_cat, held)
        kept = sum(n for c, n in per_cat.items() if c not in set(excl))
        if kept == 0:
            raise SystemExit(f"fold{k}: no training turns left for the new categories")
        (out / f"onlynew_fold{k}.json").write_text(json.dumps(excl))
        print(f"fold{k}: {len(held)} new categories, {kept} training turns kept, {len(excl)} categories excluded")


if __name__ == "__main__":
    main()
