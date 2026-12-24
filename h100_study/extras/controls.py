"""Reproduction gate and extra sensitivity analyses. Run only in cpuq."""
import json
import sys
from functools import lru_cache

import analyze as a
from common import CACHE, FOLDS, OUT, SEEDS, by_key, normalize, pair_rows, read_jsonl, summary, write_text


def save(name, obj):
    write_text(OUT / f"analysis/{name}.json", json.dumps(obj, indent=2, allow_nan=False) + "\n")


def gate(results):
    for role in ("novel", "seen"):
        r = results[role]
        if r["n"] <= 0 or not -5 <= r["delta"] <= 5:
            raise ValueError(f"R failed on {role}: {r}. Inspect the rebuild. Do not bypass this gate.")


def archive():
    a.check_archive()
    result = {label: a.contrast(*spec) for label, *spec in a.CONTRASTS if label.startswith("G")}
    result["G6"] = a.retrained()
    if result["G6"]["open"]["n"] != 3 * 223 or result["G6"]["closed"]["n"] != 3 * 206:
        raise ValueError("wrong number of archived questions")
    save("archive", result)


@lru_cache(None)
def rows(system, view):
    from agrivlm.monitor.differential import is_correct
    _, gold, aliases, _, items = a.reference()
    collected = []
    for k in FOLDS:
        if system == "top":
            ctx = by_key(read_jsonl(CACHE / f"ctx/items_fold{k}_{view}_candx.jsonl"), "item_id")
            if ctx.keys() != items[k].keys():
                raise ValueError("unmatched retrieval cases")
        for s in SEEDS:
            if system != "top":
                kind = "raw" if system == "raft" else "candx"
                collected.extend(a.naming_rows(OUT / f"fold{k}/{system}_s{s}_items_{view}_{kind}.jsonl", k, s))
                continue
            for name, item in items[k].items():
                if item["split"] != "test":
                    continue
                best = ctx[name]["candidates"][0]
                cat = item["category"]
                scores = {"naming": is_correct(best["name"], gold[cat]),
                          "strict": aliases[normalize(best["name"])] == {cat},
                          "category": best["category"] == cat}
                for metric, score in scores.items():
                    collected.append(dict(fold=k, seed=s, image=name, category=cat, role=item["role"],
                                          question=-1, metric=metric, score=float(score), test=True))
    return collected


def subset(model, view, role, metric):
    data = a.pick(rows(model, view), role, metric, True)
    if len(data) != (291 if role == "novel" else 1164) or len({r["image"] for r in data}) != 97:
        raise ValueError(f"{model} {view}: wrong test cohort")
    return data


def compare(left, right, role, metric):
    return pair_rows(subset(*left, role, metric), subset(*right, role, metric))


def per_seed(pairs):
    return [round(100 * sum(r["after"] - r["before"] for r in pairs if r["seed"] == s)
                  / sum(r["seed"] == s for r in pairs), 3) for s in SEEDS]


def controls():
    out = {}
    for metric in ("naming", "strict"):
        results = {}
        for label, before, after, role in (
            ("H1", ("raft", "fixed1"), ("candx", "fixed1"), "novel"),
            ("H2", ("candx", "seen"), ("candx", "fixed1"), "seen"),
            ("H3", ("candx", "fixed1"), ("top", "fixed1"), "novel"),
            ("H4", ("candx", "fixed1"), ("var", "fixed1"), "novel"),
            ("H5", ("raft", "full"), ("candx", "full"), "novel"),
            ("H6", ("candx", "full"), ("var", "full"), "seen"),
            ("starting accuracy", ("candx", "seen"), ("var", "seen"), "seen"),
            ("fixed update", ("candx", "seen"), ("candx", "full"), "seen"),
            ("variable update", ("var", "seen"), ("var", "full"), "seen"),
            ("new after full update", ("candx", "full"), ("var", "full"), "novel"),
        ):
            paired = compare(before, after, role, metric)
            results[label] = dict(summary(paired), per_seed_delta=per_seed(paired), reference=before, alternative=after)
        changes = [compare((m, "seen"), (m, "full"), "seen", metric) for m in ("candx", "var")]
        results["H7"] = a.change_difference(*changes)
        results["H7"]["per_seed_delta"] = [round(y - x, 3) for x, y in zip(*map(per_seed, changes))]
        out[metric] = results
    top = [r for r in subset("top", "fixed1", "novel", "category") if r["seed"] == 0]
    out["first_category"] = {"correct": sum(r["score"] for r in top), "photos": len(top)}
    save("controls", out)
    lines = ["# H. Matched naming controls on the official test photos", "",
             "Positive changes favour the second column of scores. Intervals cluster by photo. "
             "Category intervals and per-seed differences are in controls.json.", ""]
    for metric in ("naming", "strict"):
        lines.extend([f"## {metric}", "", "| Check | Reference | Alternative | Change [95%] |",
                      "|---|---:|---:|---:|"])
        for key, r in out[metric].items():
            lines.append(f"| {key} | {r.get('before', '—')} | {r.get('after', '—')} | {r['delta']} {r['photo_ci95']} |")
        lines.append("")
    write_text(OUT / "analysis/controls.md", "\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["R"]:
        result = a.reproduction()
        save("reproduction", result)
        gate(result)
    elif sys.argv[1:] == ["G"]:
        archive()
    elif sys.argv[1:] == ["H"]:
        controls()
    else:
        raise SystemExit("expected R, G or H")
