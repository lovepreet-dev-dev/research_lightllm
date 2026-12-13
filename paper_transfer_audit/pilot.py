"""Paired, inquiry-clustered AgMMU transfer analysis; run on PBS cpuq."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    raw = path.read_bytes()
    rows = {}
    for line in raw.splitlines():
        record = json.loads(line)
        key = record["question_id"]
        gold, pred = record["answer"], record["pred"]
        if key in rows or gold not in list("ABCD") or pred not in list("ABCD"):
            raise ValueError(f"Invalid prediction in {path}, question {key}")
        if record["correct"] != int(gold == pred):
            raise ValueError(f"Inconsistent scoring in {path}, question {key}")
        rows[key] = (record["faq_id"], gold, record["qtype"], int(gold == pred))
    return rows, hashlib.sha256(raw).hexdigest()


def run(root):
    base = "zs_internvl3_1b"
    models = [base, "sft_1b", "ours_1b", "wise_1b", "zs_internvl3_2b",
              "zs_qwen3b", "zs_qwen7b", "teacher"]
    hashes, scores = {}, {}
    anchor = None
    for model in models:
        for cond in ("text_none", "image", "text_all", "all"):
            file = Path(model, cond + ".jsonl")
            rows, hashes[str(file)] = read_rows(root / file)
            identity = {q: r[:3] for q, r in rows.items()}
            if anchor is None:
                anchor = identity
            if identity != anchor or len(rows) != 771:
                raise ValueError(f"Unmatched or incomplete items in {file}")
            scores[model, cond] = np.array([rows[q][3] for q in sorted(rows)])
    groups, index = np.unique([anchor[q][0] for q in sorted(anchor)], return_inverse=True)
    n = len(groups)
    counts = np.bincount(index)
    rng = np.random.default_rng(20261213)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    totals = weights @ counts

    def interval(values):
        cluster_sums = np.bincount(index, weights=values)
        bounds = np.quantile(weights @ cluster_sums / totals, [0.025, 0.975])
        return [round(x * 100, 3) for x in (values.mean(), *bounds)]

    summary = {}
    for model in models:
        summary[model] = {}
        for txt, img in [("text_none", "image"), ("text_all", "all")]:
            t, v = scores[model, txt], scores[model, img]
            dt, dv = t - scores[base, txt], v - scores[base, img]
            summary[model][img] = {key: interval(values) for key, values in
                [("text", t), ("with_image", v), ("image_gain", v-t), ("delta_text", dt),
                 ("delta_with_image", dv), ("delta_image_gain", dv-dt)]}
    return dict(questions=len(index), inquiries=n, models=summary, sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.source)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(args.output)
