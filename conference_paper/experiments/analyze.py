"""Analysis of experiments A-E and G (run on cpuq: jobs/analysis.sh). Endpoints and rules: PLAN.md.

Every contrast is paired case by case and resampled by photo (10,000 draws); a second interval resamples categories.
Missing prediction files are listed and their contrasts skipped, so the script can run while jobs are unfinished.
SEED_LIST=0 looks at the first seed only; conclusions use all three seeds. Writes outputs/conf/analysis/
{results.json,report.md}. With three seeds the published CanDx numbers are recomputed first and must match.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from functools import lru_cache

import numpy as np

from common import (AGRI, CACHE, DATA, FOLDS, OLD, OUT, by_key, cluster_interval, normalize, pair_rows, read_jsonl,
                    summary, write_text)

SEEDS = [int(s) for s in os.environ.get("SEED_LIST", "0+1+2").split("+")]     # fewer seeds: progress check only

OUT_PW, CACHE_PW = AGRI / "outputs/conf_pw", AGRI / "cache/conf_pw"
# system -> (folder with fold<k>/, file stem, kind of context)
SYSTEMS = {
    "sft": (OLD, "sft", "none"), "sft_raw": (OLD, "sft", "raw"), "sft_list": (OLD, "sft", "candx"),
    "candx": (OLD, "candx", "candx"), "candx0": (OLD, "candx0", "candx"),
    "raft": (OUT, "raft", "raw"), "names": (OUT, "names", "names"),
    "var": (OUT, "var", "candx"), "var0": (OUT, "var0", "candx"),
    "base": (OUT, "base", "none"), "seq": (OUT, "seq", "none"), "replay": (OUT, "replay", "none"),
}
PW_SYSTEMS = {"sft": "none", "sft_raw": "raw", "sft_list": "candx", "raft": "raw", "candx": "candx", "candx0": "candx",
              "var": "candx"}
# (label, reference, alternative, role, metric, official test photos only); positive = the alternative is better
CONTRASTS = [
    ("A1 primary: CanDx vs student TRAINED with raw cases", "raft", "candx", "novel", "naming", False),
    ("A2 list instead of cases, no renaming", "raft", "candx0", "novel", "naming", False),
    ("A3 CanDx vs raw-trained, open questions", "raft", "candx", "novel", "open", False),
    ("A4 training with raw cases vs using them untrained", "sft_raw", "raft", "novel", "naming", False),
    ("B1 primary: names only vs full CanDx prompt", "candx", "names", "novel", "naming", False),
    ("B2 names only, open questions", "candx", "names", "novel", "open", False),
    ("C2 variable library, new diseases", "candx", "var", "novel", "naming", False),
    ("C3 variable library, new diseases, open questions", "candx", "var", "novel", "open", False),
    ("C4 variable library without renaming, new diseases", "candx0", "var0", "novel", "naming", False),
    ("D1 primary: replay, known diseases after the update", "base", "replay", "seen", "open", True),
    ("D2 replay, known names after the update", "base", "replay", "seen", "naming", True),
    ("D3 new photos only, known diseases", "base", "seq", "seen", "open", True),
    ("D4 replay vs CanDx, new names", "candx", "replay", "novel", "naming", True),
    ("D5 replay vs CanDx, new open questions", "candx", "replay", "novel", "open", True),
    ("D6 new photos only vs CanDx, new names", "candx", "seq", "novel", "naming", True),
    ("G1 CanDx vs untrained raw cases, new names", "sft_raw", "candx", "novel", "naming", False),
    ("G2 CanDx vs untrained raw cases, new open questions", "sft_raw", "candx", "novel", "open", False),
    ("G3 CanDx vs no context, new open questions", "sft", "candx", "novel", "open", False),
    ("G4 renaming, new names", "candx0", "candx", "novel", "naming", False),
    ("G5 renaming, new open questions", "candx0", "candx", "novel", "open", False),
]
UPDATES = ("candx", "candx0", "raft", "names", "var", "var0")          # same weights, library before -> after


class Missing(Exception):
    pass


def load(path):
    if not path.exists():
        raise Missing(str(path.relative_to(AGRI)))
    return read_jsonl(path)


# ---------------------------------------------------------------- score lists
@lru_cache(maxsize=None)
def reference():
    from agrivlm.cct import category_names
    from agrivlm.data import build_train_pairs, load_vqa_bench
    questions = load_vqa_bench(DATA / "vqa/agri_llava_vqa_test_question.jsonl", DATA / "vqa/agri_llava_vqa_test_answer.json")
    gold = json.loads((CACHE / "names.json").read_text())["gold"]
    alias = defaultdict(set)
    for cat, names in category_names(build_train_pairs(DATA, ("vqa",))).items():
        for name in names:
            alias[normalize(name)].add(cat)
    held = [set(f) for f in json.loads((OLD / "folds.json").read_text())["folds"]]
    items = [by_key(read_jsonl(CACHE / f"items_fold{k}.jsonl"), "item_id") for k in FOLDS]
    return questions, gold, alias, held, items


def naming_rows(path, fold: int, seed: int) -> list[dict]:
    from agrivlm.monitor.differential import is_correct
    _, gold, alias, _, items = reference()
    pred = by_key(load(path), "item_id")
    if pred.keys() != items[fold].keys():
        raise ValueError(f"{path}: incomplete")
    rows = []
    for name, item in items[fold].items():
        if item["role"] not in ("novel", "seen"):
            continue
        cat, answer = item["category"], pred[name]["answer"]
        for metric, score in (("naming", is_correct(answer, gold[cat])), ("strict", alias[normalize(answer)] == {cat})):
            rows.append({"fold": fold, "seed": seed, "image": name, "category": cat, "role": item["role"], "question": -1,
                         "metric": metric, "score": float(score), "test": item["split"] == "test"})
    return rows


def question_rows(path, fold: int, seed: int) -> list[dict]:
    from agrivlm.eval.agri_vqa import score_official
    questions, _, _, held, _ = reference()
    pred = by_key(load(path), "question_id")
    scored = score_official(questions, [pred[q["question_id"]] for q in questions])[1]
    return [{"fold": fold, "seed": seed, "image": q["image"], "category": q["category"], "question": q["question_id"],
             "role": "novel" if q["category"] in held[fold] else "seen", "metric": q["answer_type"].lower(),
             "score": float(s["score"]), "test": True} for q, s in zip(questions, scored)]


@lru_cache(maxsize=None)
def scores(system: str, view: str = "full") -> tuple:
    folder, stem, ctx = SYSTEMS[system]
    tail = "none" if ctx == "none" else f"{view}_{ctx}"
    rows = []
    for k in FOLDS:
        for s in SEEDS:
            rows += naming_rows(folder / f"fold{k}/{stem}_s{s}_items_{tail}.jsonl", k, s)
            rows += question_rows(folder / f"fold{k}/{stem}_s{s}_vqa_{tail}.jsonl", k, s)
    return tuple(rows)


def pick(rows, role: str, metric: str, test: bool = False) -> list[dict]:
    return [r for r in rows if r["role"] == role and r["metric"] == metric and (r["test"] or not test)]


# ---------------------------------------------------------------- analyses
def contrast(ref: str, alt: str, role: str, metric: str, test: bool) -> dict:
    return summary(pair_rows(pick(scores(ref), role, metric, test), pick(scores(alt), role, metric, test)))


def update(system: str, metric: str) -> tuple[dict, list[dict]]:
    """Known diseases, same weights: library without -> with the photos of the new diseases."""
    pairs = pair_rows(pick(scores(system, "seen"), "seen", metric), pick(scores(system, "full"), "seen", metric))
    return summary(pairs), pairs


def change_difference(ref: list[dict], alt: list[dict]) -> dict:
    """Change of ``alt`` minus change of ``ref`` (points); positive = the alternative loses less."""
    a, b = ([{**r, "change": r["after"] - r["before"]} for r in rows] for rows in (ref, alt))
    joined = pair_rows(a, b, "change", "change")
    d = [100 * (r["after"] - r["before"]) for r in joined]
    return {"n": len(d), "delta": round(float(np.mean(d)), 2),
            "photo_ci95": np.round(cluster_interval(d, [r["image"] for r in joined]), 2).tolist(),
            "category_ci95": np.round(cluster_interval(d, [r["category"] for r in joined]), 2).tolist()}


def retrained() -> dict:
    """G6: CanDx vs a student trained on all categories, on the questions of new diseases."""
    full = []
    for s in SEEDS:
        path = OLD / f"full/sft_s{s}_vqa_none.jsonl"
        for k in FOLDS:
            full += question_rows(path, k, s)
    out = {m: summary(pair_rows(pick(full, "novel", m), pick(scores("candx"), "novel", m))) for m in ("open", "closed")}
    lo, hi = out["open"]["photo_ci90"]
    out["equivalent_within_5_points"] = bool(lo > -5 and hi < 5)      # two one-sided tests at 5%
    return out


def reproduction() -> dict:
    """The CanDx model of fold 0, seed 0, trained again with the rebuilt contexts, against the archived one."""
    a, b = (naming_rows(d / "fold0/candx_s0_items_full_candx.jsonl", 0, 0) for d in (OLD, OUT))
    old, new = (by_key(load(d / "fold0/candx_s0_items_full_candx.jsonl"), "item_id") for d in (OLD, OUT))
    same = np.mean([normalize(old[i]["answer"]) == normalize(new[i]["answer"]) for i in old])
    return {"same_answer": round(100 * float(same), 1),
            **{role: summary(pair_rows(pick(a, role, "naming"), pick(b, role, "naming"))) for role in ("novel", "seen")}}


@lru_cache(maxsize=None)
def plantwild_scores(system: str, view: str = "full") -> tuple:
    from agrivlm.monitor.differential import is_correct
    classes = json.loads((CACHE_PW / "classes.json").read_text())
    ctx = PW_SYSTEMS[system]
    stem = "sft" if system.startswith("sft") else system
    tail = "none" if ctx == "none" else f"{view}_{ctx}"
    rows = []
    for k in FOLDS:
        items = by_key(read_jsonl(CACHE_PW / f"items_fold{k}.jsonl"), "item_id")
        for s in SEEDS:
            pred = by_key(load(OUT_PW / f"fold{k}/{stem}_s{s}_items_{tail}.jsonl"), "item_id")
            if pred.keys() != items.keys():
                raise ValueError(f"plantwild {system} fold {k} seed {s}: incomplete")
            for name, item in items.items():
                truth, answer = classes[item["category"]]["answer"], pred[name]["answer"]
                for metric, score in (("exact", normalize(answer) == normalize(truth)), ("naming", is_correct(answer, [truth]))):
                    rows.append({"fold": k, "seed": s, "image": name, "category": item["category"], "role": item["role"],
                                 "question": -1, "metric": metric, "score": float(score), "test": True})
    return tuple(rows)


def plantwild() -> dict:
    out = {}

    def add(label, make):
        try:
            out[label] = make()
        except (Missing, FileNotFoundError) as e:
            out[label] = {"missing": str(e)}

    def versus(ref, alt, role):
        return lambda: summary(pair_rows(pick(plantwild_scores(ref), role, "exact"), pick(plantwild_scores(alt), role, "exact")))

    def moved(system, metric="exact"):
        return pair_rows(pick(plantwild_scores(system, "seen"), "seen", metric), pick(plantwild_scores(system), "seen", metric))

    add("E1 primary: CanDx vs raw-trained, new names", versus("raft", "candx", "novel"))
    add("E1b CanDx vs untrained raw cases, new names", versus("sft_raw", "candx", "novel"))
    add("E2 primary: known names, library before -> after (CanDx)", lambda: summary(moved("candx")))
    add("E2b the same with token F1", lambda: summary(moved("candx", "naming")))
    add("E3 variable library: known names, before -> after", lambda: summary(moved("var")))
    add("E4 change of variable library minus change of CanDx", lambda: change_difference(moved("candx"), moved("var")))
    add("E5 variable library vs CanDx, new names", versus("candx", "var", "novel"))
    add("E6 renaming, new names", versus("candx0", "candx", "novel"))
    add("E7 first retrieved name", first_name)
    return out


def first_name() -> dict:
    out = {}
    for view in ("seen", "full"):
        hits = defaultdict(list)
        for k in FOLDS:
            items = by_key(read_jsonl(CACHE_PW / f"items_fold{k}.jsonl"), "item_id")
            for row in load(CACHE_PW / f"ctx/items_fold{k}_{view}_candx.jsonl"):
                item = items[row["item_id"]]
                hits[item["role"]].append(row["candidates"][0]["category"] == item["category"])
        out[view] = {role: round(100 * float(np.mean(v)), 2) for role, v in hits.items()}
    return out


def check_archive() -> None:
    """The published values must come out again before anything new is reported (they are means of three seeds)."""
    if SEEDS != [0, 1, 2]:
        return
    known = update("candx", "naming")[0]
    got = (known["before"], known["after"], known["lost"], known["repaired"])
    if got != (46.74, 41.32, 85, 22):
        raise SystemExit(f"archived update audit not reproduced: {got}")
    new = contrast("sft_raw", "candx", "novel", "naming", False)
    if (round(new["before"], 1), round(new["after"], 1)) != (15.1, 35.8):
        raise SystemExit(f"archived primary endpoint not reproduced: {new}")
    questions = contrast("sft_raw", "candx", "novel", "open", False)
    if (round(questions["before"], 1), round(questions["after"], 1)) != (31.6, 40.8):
        raise SystemExit(f"archived open-question result not reproduced: {questions}")


def line(label: str, r: dict) -> str:
    if "missing" in r:
        return f"| {label} | not available: {r['missing']} | | | |"
    if "delta" not in r:
        return f"| {label} | {json.dumps(r)} | | | |"
    sides = f"{r['before']} -> {r['after']}" if "before" in r else ""
    moves = f"{r['lost']} / {r['repaired']} (of {r['prior_correct']})" if "lost" in r else ""
    return f"| {label} | {sides} | {r['delta']:+.2f} {r['photo_ci95']} | {r['category_ci95']} | {moves} |"


def main() -> None:
    check_archive()
    result = {"contrasts": {}, "updates": {}}

    def attempt(section: str, label: str, make) -> None:
        try:
            result[section][label] = make()
        except (Missing, FileNotFoundError) as e:
            result[section][label] = {"missing": str(e)}

    attempt("contrasts", "R reproduction of one archived model", reproduction)
    for label, *spec in CONTRASTS:
        attempt("contrasts", label, lambda spec=spec: contrast(*spec))
    attempt("contrasts", "G6 CanDx vs training on all categories", retrained)
    for system in UPDATES:
        for metric in ("naming", "strict", "open", "closed"):
            attempt("updates", f"{system}, {metric}", lambda: update(system, metric)[0])
    for ref, alt, tag in (("candx", "var", "C1 primary"), ("candx0", "var0", "C1b no renaming"), ("candx", "names", "B3")):
        for metric in ("naming", "open"):
            attempt("updates", f"{tag}: change of {alt} minus change of {ref}, {metric}",
                    lambda: change_difference(update(ref, metric)[1], update(alt, metric)[1]))
    result["plantwild"] = plantwild()
    head = "| Comparison | Reference -> alternative | Difference [photo 95%] | Category 95% | Lost / repaired |\n|---|---|---|---|---|"
    text = ["# Results of experiments A-E and G", "", "Generated by analyze.py. Positive differences favour the second system.",
            f"Training seeds: {SEEDS}." + ("" if SEEDS == [0, 1, 2] else " PROGRESS CHECK ONLY, not a result."), ""]
    for section, rows in result.items():
        text += [f"## {section}", "", head, *(line(k, v) for k, v in rows.items()), ""]
    write_text(OUT / "analysis/results.json", json.dumps(result, indent=1))
    write_text(OUT / "analysis/report.md", "\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
