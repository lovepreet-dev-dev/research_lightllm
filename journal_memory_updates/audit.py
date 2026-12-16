"""Paired before/after audit. Read-only access to the original experiments."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from agrivlm.data import build_train_pairs, load_vqa_bench
from agrivlm.cct import category_names
from agrivlm.eval.agri_vqa import score_official
from agrivlm.monitor.differential import is_correct

ROOT = Path.home() / "agrivlm"
DATA = Path.home() / "data/agri_llava"
CACHE = ROOT / "cache/f14"
OUT = ROOT / "outputs/f14"
HASHES = {}


def read(path):
    raw = path.read_bytes()
    HASHES[str(path.relative_to(Path.home()))] = hashlib.sha256(raw).hexdigest()
    return raw


def index(rows, key):
    result = {r[key]: r for r in rows}
    if not rows or len(result) != len(rows):
        raise ValueError(f"Missing or duplicate {key}")
    return result


def load(path, key, reference=None):
    rows = index([json.loads(s) for s in read(path).splitlines()], key)
    if reference is not None:
        if rows.keys() != reference.keys():
            raise ValueError(f"Incomplete IDs in {path.name}")
        for identifier, row in rows.items():
            for field in ("category", "role", "answer_type"):
                if field in reference[identifier] and row[field] != reference[identifier][field]:
                    raise ValueError(f"Mismatch in {path.name}: {identifier}, {field}")
    return rows


def interval(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row["after"] - row["before"])
    total = np.array([sum(v) for v in groups.values()])
    count = np.array([len(v) for v in groups.values()])
    draws = np.random.default_rng(20261216).integers(len(groups), size=(10000, len(groups)))
    return np.round(np.percentile(100 * total[draws].sum(1) / count[draws].sum(1), [2.5, 97.5]), 3).tolist()


def summarize(rows):
    before, after = np.array([(r["before"], r["after"]) for r in rows]).T
    losses = (before >= .8) & (after < .5)
    gains = (after >= .8) & (before < .5)
    if rows[0]["metric"] != "open" and not np.isclose((after-before).sum(), gains.sum()-losses.sum()):
        raise ValueError("Transition count mismatch")
    return dict(n=len(rows), photos=len({r["image"] for r in rows}),
                before=round(100*before.mean(), 4), after=round(100*after.mean(), 4),
                delta=round(100*(after-before).mean(), 4), losses=int(losses.sum()), repairs=int(gains.sum()),
                prior_correct=int((before >= .8).sum()), both_correct=int(((before >= .8) & (after >= .8)).sum()),
                both_wrong=int(((before < .5) & (after < .5)).sum()),
                image_ci=interval(rows, "image"), category_ci=interval(rows, "category"))


def normalize(answer):
    return " ".join(re.findall(r"\w+", answer.lower().replace("_", " ")))


def audit():
    qfile = DATA / "vqa/agri_llava_vqa_test_question.jsonl"
    afile = DATA / "vqa/agri_llava_vqa_test_answer.json"
    for path in (qfile, afile, DATA / "vqa/agri_llava_vqa_train.json"):
        read(path)
    questions = load_vqa_bench(qfile, afile)
    qmap = index(questions, "question_id")
    train = build_train_pairs(DATA, ("vqa",))
    eligible = {r["image"] for r in build_train_pairs(DATA, ("vqa",), exclude_val=True)}
    aliases = defaultdict(set)
    for category, names in category_names(train).items():
        for name in names:
            aliases[normalize(name)].add(category)
    folds = json.loads(read(OUT / "folds.json"))["folds"]
    gold = json.loads(read(CACHE / "names.json"))["gold"]
    if len(folds) != 5 or len(qmap) != 429 or len(set.union(*map(set, folds))) != 102:
        raise ValueError("Unexpected dataset version")
    rows, sequential, memory = [], [], []
    transitions = Counter()
    for fold, held in enumerate(folds):
        directory = OUT / f"fold{fold}"
        items = load(CACHE / f"items_fold{fold}.jsonl", "item_id")
        def predictions(stem, kind, view):
            key, reference = ("item_id", items) if kind == "items" else ("question_id", qmap)
            return load(directory / f"{stem}_{kind}_{view}_candx.jsonl", key, reference)

        pools = [load(directory / f"candx_s0_cand_{view}.jsonl", "item_id", items)
                 for view in ("seen", "full")]
        updates = [load(ROOT / f"outputs/f14e/fold{fold}/{stage}_s0_items_none.jsonl", "item_id", items)
                   for stage in ("base", "seq")]
        legacy = predictions("candx_s0", "items", "full")
        for image, item in items.items():
            cat = item["category"]
            previous, current = [[c for c in p[image]["pool"] if c["source"] == "memory"] for p in pools]
            if item["role"] == "novel":
                if cat not in held or not current:
                    raise ValueError(image)
                memory.append([current[0]["category"] == cat, is_correct(current[0]["name"], gold[cat]),
                               cat in [c["category"] for c in current]])
                seq = dict(image=image, category=cat, fold=fold, split=item["split"], trained=image in eligible)
                for label, model in zip(("base", "seq", "candx"), [*updates, legacy]):
                    seq[label] = int(is_correct(model[image]["answer"], gold[cat]))
                sequential.append(seq)
            if item["role"] == "seen":
                a, b = [[c["category"] for c in candidates] for candidates in (previous, current)]
                transitions["new_top"] += int(b[0] in held)
                transitions["removed"] += int(cat in a and cat not in b)
                transitions["unchanged_order"] += int(a == b)
                transitions["exact_loss"] += int(a[0] == cat and b[0] != cat)
                transitions["exact_prior"] += int(a[0] == cat)
                transitions["exact_after"] += int(b[0] == cat)
                transitions["count"] += 1

        for model in ("candx", "candx0"):
            for seed in range(3):
                stem = f"{model}_s{seed}"
                common = dict(model=model, seed=seed, fold=fold)
                names = [predictions(stem, "items", v) for v in ("seen", "full")]
                for image, item in items.items():
                    if item["role"] != "seen":
                        continue
                    cat = item["category"]
                    answers = [m[image]["answer"] for m in names]
                    matches = [aliases[normalize(a)] for a in answers]
                    scores = {"naming": [int(is_correct(a, gold[cat])) for a in answers],
                              "unique_alias": [int(m == {cat}) for m in matches],
                              "ambiguous": [int(len(m) > 1) for m in matches]}
                    for metric, (before, after) in scores.items():
                        rows.append(dict(**common, image=image, category=cat, question=-1, metric=metric,
                                         before=before, after=after))
                qa = []
                for view in ("seen", "full"):
                    preds = predictions(stem, "vqa", view)
                    qa.append(score_official(questions, [preds[q] for q in qmap])[1])
                for q, a, b in zip(questions, *qa):
                    if q["category"] not in held:
                        rows.append(dict(**common, image=q["image"], category=q["category"],
                                         question=q["question_id"], metric=q["answer_type"].lower(),
                                         before=a["score"], after=b["score"]))
    if len(sequential) != 482 or len({r["image"] for r in sequential}) != 482 or transitions["count"] != 388:
        raise ValueError("Fold support mismatch")
    by_metric = defaultdict(list)
    for r in rows:
        by_metric[r["model"] + "_" + r["metric"]].append(r)
    result = {k: summarize(v) for k, v in by_metric.items()}
    result["strata"] = {}
    for key, subset in by_metric.items():
        for field, n in (("seed", 3), ("fold", 5)):
            for value in range(n):
                data = [r for r in subset if r[field] == value]
                result["strata"][f"{key}_{field}{value}"] = [round(100*np.mean([r[f] for r in data]), 3)
                                                            for f in ("before", "after")]
    result["retrieval"] = transitions
    result["memory"] = np.round(100*np.mean(memory, axis=0), 4).tolist()
    result["update"] = {}
    pixels = defaultdict(set)
    for r in sequential:
        with Image.open(DATA / "vqa/images" / r["image"]) as im:
            digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        pixels[digest].add(r["split"])
    result["cross_split_pixel_matches"] = sum(len(s) > 1 for s in pixels.values())
    for label, subset in {"all": sequential, "training": [r for r in sequential if r["trained"]],
                          "validation": [r for r in sequential if r["split"] == "train" and not r["trained"]],
                          "test": [r for r in sequential if r["split"] == "test"]}.items():
        result["update"][label] = dict(n=len(subset), **{k: round(100*np.mean([r[k] for r in subset]), 3)
                                                       for k in ("base", "seq", "candx")})
    result["update_test_comparison"] = summarize([dict(**r, metric="naming", before=r["candx"], after=r["seq"])
                                                 for r in sequential if r["split"] == "test"])
    print({k:v for k,v in result.items() if k != "strata"})
    anchors = {"candx_naming": (46.7, 41.3), "candx_open": (45.4, 43.8),
               "candx0_naming": (51.0, 48.9), "candx0_open": (45.7, 44.5)}
    for key, pair in anchors.items():
        if tuple(round(result[key][k], 1) for k in ("before", "after")) != pair:
            raise ValueError(key)
    if np.round(result["memory"], 1).tolist() != [44.4, 52.5, 77.4]:
        raise ValueError("Candidate pools disagree with originals")
    for name, data in [("pairs", rows), ("update", sequential)]:
        tmp = Path(f"results/{name}.tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        tmp.replace(tmp.with_suffix(".csv"))
    for name, data in [("inputs", HASHES), ("audit", result)]:
        tmp = Path(f"results/{name}.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(tmp.with_suffix(".json"))


if __name__ == "__main__":
    audit()
