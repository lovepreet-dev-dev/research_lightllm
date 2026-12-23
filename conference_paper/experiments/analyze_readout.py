"""Analysis of experiment F: tuned minus original model, by photo condition and readout (run on cpuq).

Outcome per question: letter readout = share of the four option orders answered correctly; text readout = 1 if the right
option has the highest mean log-probability. Intervals resample whole inquiries (faq_id), 10,000 draws.
Primary (PLAN.md): the tuned-minus-original change of (aligned - mismatched) accuracy under the text readout.

  python ../conference_paper/experiments/analyze_readout.py outputs/conf_f
"""
import json
import sys
from pathlib import Path

import numpy as np

from common import by_key, cluster_interval, read_jsonl, write_text

IMAGES = ("aligned", "none", "mismatched")


def outcomes(rows: dict) -> dict[tuple[str, str], np.ndarray]:
    ids = sorted(rows)
    gold = np.array([rows[i]["gold"] for i in ids])
    out = {}
    for image in IMAGES:
        letter = np.array([rows[i]["letter"][image] for i in ids])                 # question, order, option
        out["letter", image] = (letter.argmax(-1) == gold[:, None]).mean(1)
        out["letter_original_order", image] = (letter[:, 0].argmax(-1) == gold).astype(float)
        text = np.array([rows[i]["text"][image] for i in ids])
        prior = np.array([rows[i]["prior"] for i in ids])
        out["text", image] = (text.argmax(-1) == gold).astype(float)
        out["text_minus_prior", image] = ((text - prior).argmax(-1) == gold).astype(float)
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    models = {p.stem: by_key(read_jsonl(p), "question_id") for p in sorted(folder.glob("*.jsonl"))}
    tuned = [m for m in models if m.startswith("sft_s")]
    if "base" not in models or not tuned:
        raise SystemExit("need base.jsonl and at least one sft_s<seed>.jsonl")
    base = models["base"]
    for name, rows in models.items():
        if rows.keys() != base.keys() or any(rows[i]["gold"] != base[i]["gold"] or rows[i]["donor"] != base[i]["donor"] for i in base):
            raise SystemExit(f"{name}: other questions, answers or donors than base")
    inquiries = [base[i]["faq_id"] for i in sorted(base)]
    acc = {m: outcomes(r) for m, r in models.items()}

    def estimate(values) -> list[float]:
        values = 100 * np.asarray(values, float)
        return [round(float(x), 2) for x in (values.mean(), *cluster_interval(values, inquiries))]

    result = {"questions": len(base), "inquiries": len(set(inquiries)), "tuned_models": tuned,
              "accuracy": {m: {" / ".join(k): estimate(v) for k, v in a.items()} for m, a in acc.items()}, "contrasts": {}}
    for readout in ("letter", "letter_original_order", "text", "text_minus_prior"):
        o = acc["base"]
        change = {i: [acc[m][readout, i] - o[readout, i] for m in tuned] for i in IMAGES}
        result["contrasts"][readout] = {
            "change with own photos": estimate(np.mean(change["aligned"], 0)),
            "change without photos": estimate(np.mean(change["none"], 0)),
            "change of (own - other photos)": estimate(np.mean(change["aligned"], 0) - np.mean(change["mismatched"], 0)),
            "change of (own - no photos)": estimate(np.mean(change["aligned"], 0) - np.mean(change["none"], 0)),
            "per seed, change of (own - other photos)":
                {m: estimate(a - b) for m, a, b in zip(tuned, change["aligned"], change["mismatched"])}}
    write_text(folder / "analysis.json", json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
