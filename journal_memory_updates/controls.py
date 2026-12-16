"""Exploratory recognition controls on the same training-only proxy images."""
import json
from pathlib import Path

import numpy as np

from study import design, evaluate


def predict(x, query, library, rule):
    ids = np.array(sorted(library))
    counts = np.array([len(library[c]) for c in ids])
    ref = x[np.concatenate([library[c] for c in ids])]
    membership = np.repeat(np.eye(len(ids)), counts, axis=0)
    if rule == "centroid":
        means = membership.T @ ref
        scores = x[query] @ (means / np.linalg.norm(means, axis=1, keepdims=True)).T
    elif rule == "ridge":
        # Primal ridge, unpenalized data sum, lambda=1, no intercept.
        train = ref.astype(np.float64)
        w = np.linalg.solve(train.T @ train + np.eye(ref.shape[1]), train.T @ membership)
        scores = x[query] @ w
    else:
        sims = x[query] @ ref.T
        if rule == "vote":
            scores = np.exp(20*(sims-1)) @ membership / counts
        elif rule == "nearest":
            scores = np.maximum.reduceat(sims, np.cumsum(counts)-counts, axis=1)
        else:
            raise ValueError("Unknown classifier")
    return ids, scores


def pilot(dataset, seed):
    folder = Path("private") / dataset
    rows = json.loads((folder / "records.json").read_bytes())
    x = np.load(folder / "student.npy", allow_pickle=False)
    _, _, y, pool, new, additions, cal, test, _ = design(rows, dataset, seed, 5, True)
    query = np.concatenate([cal, test])
    result = {}
    for method, count in (("nearest", 20), ("nearest", 30), ("nearest", 5),
                          ("centroid", 20), ("vote", 20), ("ridge", 20)):
        lib = {c:a[:count] for c,a in pool.items()}
        ids, base_scores = predict(x, query, lib, method)
        base = ids[base_scores.argmax(1)]
        predicted, margins = [], []
        for t in range(4):
            lib.update({c:additions[c] for c in new[t::4]})
            categories, matrix = predict(x, query, lib, method)
            incoming = np.isin(categories, new)
            margins.append(matrix[:,incoming].max(1)-matrix[:,~incoming].max(1))
            predicted.append(categories[matrix.argmax(1)])
        scores = np.column_stack(margins)
        summary, _ = evaluate(base, np.column_stack(predicted), {"margin":scores}, y[query],
                              len(cal), np.isin(y[query], new), .02)
        familiar = ~np.isin(y[test], new)
        stats = {"base_accuracy":float(100*np.mean(base[len(cal):][familiar] == y[test][familiar]))}
        for m in ("expanded", "margin"):
            stats[m] = {k:v for k,v in summary["methods"][m].items() if k in
                        ("harmed", "old_correct", "risk", "new_macro", "upper95")}
        result[method+str(count)] = stats
    ref = json.loads(Path(f"results/pilot_{dataset}_student_5_{seed}.json").read_text())
    for m in ("expanded", "margin"):
        for k, v in result["nearest20"][m].items():
            if v != ref["0.02"]["methods"][m][k]:
                raise ValueError(f"Nearest baseline mismatch {dataset} {seed} {m} {k}")
    return result


def main():
    out = {}
    for dataset in ("plantwild", "paddy"):
        runs = [pilot(dataset, seed) for seed in range(20261216, 20261226)]
        summary = {}
        for key in runs[0]:
            means = {"old":float(np.mean([r[key]["base_accuracy"] for r in runs]))}
            for rule in ("expanded","margin"):
                means[rule] = {k:float(np.mean([r[key][rule][k] for r in runs])) for k in ("risk","new_macro")}
                means[rule]["within"] = sum(r[key][rule]["risk"] <= 2 for r in runs)
            summary[key] = means
        out[dataset] = dict(mean=summary, schedules=dict(zip(range(20261216, 20261226), runs)))
        print(dataset, summary)
    tmp = Path("results/controls.tmp")
    tmp.write_text(json.dumps(out, indent=2)+"\n")
    tmp.replace(tmp.with_suffix(".json"))


if __name__ == "__main__":
    main()
