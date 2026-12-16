"""Reduce complete sets of training-only schedules. Keep missing learner runs visible."""
import json
from pathlib import Path
from statistics import mean


def save(name, text):
    tmp = Path("results") / (name + ".tmp")
    tmp.write_text(text)
    tmp.replace(Path("results") / name)


def summary():
    out = {}
    table = []
    for dataset, title in (("plantwild", "PlantWild"), ("paddy", "Rice")):
        runs = []
        for seed in range(20261216, 20261226):
            row = json.loads(Path(f"results/pilot_{dataset}_student_5_{seed}.json").read_text())
            if not row["pilot"] or row["seed"] != seed or row["dataset"] != dataset:
                raise ValueError("Run metadata mismatch")
            runs.append(row)
        for key in ("study_sha256", "router_sha256", "features_sha256", "records_sha256"):
            if len({r[key] for r in runs}) != 1:
                raise ValueError("Inconsistent source or feature version")
        out[dataset] = {}
        for method in ("expanded", "margin", "global", "local"):
            rows = [r["0.02"]["methods"][method] for r in runs if method in r["0.02"]["methods"]]
            if not rows:
                continue
            acc = mean(v["new_macro"] for v in rows)
            risk = mean(v["risk"] for v in rows)
            within = sum(v["risk"] <= 2 for v in rows)
            out[dataset][method] = dict(n=len(rows), mean_accuracy=acc, mean_risk=risk, meets_target=within)
            table.append(f"{title} & {method.capitalize()} & {len(rows)} & {acc:.2f} & {risk:.2f} & {within} "+r"\\")
        pairs = []
        for r in runs:
            m = r["0.02"]["methods"]
            if "local" in m:
                pairs.append(dict(seed=r["seed"], local_minus_margin=round(m["local"]["new_macro"]-m["margin"]["new_macro"],4),
                                  both_within=max(m["local"]["risk"], m["margin"]["risk"])<=2,
                                  margin=m["margin"]["new_macro"], local=m["local"]["new_macro"]))
        out[dataset]["paired"] = pairs
        if pairs:
            out[dataset]["paired_delta"] = mean(v["local_minus_margin"] for v in pairs)
        table.append(r"\addlinespace")
    save("schedule_summary.json", json.dumps(out, indent=2)+"\n")
    save("schedule_rows.tex", "\n".join(table[:-1])+"\n")


if __name__ == "__main__":
    summary()
