"""Feasibility probe (2026-12-10) for a differential-diagnosis design: on identification questions, how often does
the student's greedy answer / its 5 samples / the names of the categories of the retrieved memory cases contain a
correct answer (official F1 >= 0.5)? Uses existing plan-13 files only (split students, seed 0). Exploratory.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import Data  # noqa: E402

from agrivlm.cct import ID_RE  # noqa: E402
from agrivlm.data import category_from_image  # noqa: E402
from agrivlm.third_party.agri_llava_eval.evaluate_metrics import calculate_f1score  # noqa: E402
from agrivlm.third_party.agri_llava_eval.glossary import normalize_word  # noqa: E402

O = Path("outputs/f13")


def f1(a: str, b: str) -> float:
    return float(calculate_f1score(normalize_word(str(a).lower()), normalize_word(str(b).lower()))[0])


def main() -> None:
    D = Data()
    # canonical candidate name per category: most frequent short answer to its identification questions in training
    ans = collections.defaultdict(collections.Counter)
    for t in D.train:
        a = t["answer"].strip().rstrip(".")
        if ID_RE.search(t["question"]) and 0 < len(a.split()) <= 6 and a.lower() not in {"yes", "no"}:
            ans[t["category"]][a] += 1
    names = {c: [a for a, _ in cnt.most_common(3)] for c, cnt in ans.items()}
    is_id = np.array([r["answer_type"] == "OPEN" and bool(ID_RE.search(r["question"])) for r in D.test])
    print("identification questions in test:", int(is_id.sum()), "of", len(D.test), "; categories with ID names:", len(names))
    out = {}
    for s in (0, 1, 2):
        greedy = {json.loads(x)["question_id"]: json.loads(x)["answer"] for x in (O / f"split{s}/sft_s0.jsonl").read_text().splitlines()}
        samp = {json.loads(x)["question_id"]: json.loads(x)["samples"] for x in (O / f"split{s}/sft_s0_samples.jsonl").read_text().splitlines()}
        mem = {}
        for m in ("seen_nd", "seen+1_nd", "full_nd"):
            mem[m] = {json.loads(x)["question_id"]: json.loads(x)["retrieved"] for x in (O / f"rag/test_{m}_split{s}.jsonl").read_text().splitlines()}
        rows = []
        for i, r in enumerate(D.test):
            if not is_id[i]:
                continue
            q, g = r["question_id"], r["answer"]
            row = {"novel": bool(D.nov_q[s][i]), "greedy": f1(greedy[q], g), "samples5": max(f1(x, g) for x in samp[q])}
            for m, ret in mem.items():
                cands = []
                for h in ret[q]:
                    c = category_from_image(h["image"])
                    for nm in names.get(c, [c.replace("_", " ")])[:1]:
                        if nm not in cands:
                            cands.append(nm)
                for k in (1, 3, 5):
                    row[f"{m}@{k}"] = max([f1(x, g) for x in cands[:k]] or [0.0])
                row[f"{m}_ncand"] = len(cands)
            row["union_full_nd"] = max(row["samples5"], row["full_nd@5"])
            row["union_seen_nd"] = max(row["samples5"], row["seen_nd@5"])
            rows.append(row)
        res = {}
        for grp in ("seen", "novel"):
            sel = [x for x in rows if x["novel"] == (grp == "novel")]
            res[grp] = {"n": len(sel)}
            for key in [k for k in sel[0] if k not in ("novel",) and not k.endswith("_ncand")]:
                v = np.array([x[key] for x in sel])
                res[grp][key] = {"meanF1": round(100 * float(v.mean()), 1), "cover@0.5": round(100 * float((v >= 0.5).mean()), 1)}
            res[grp]["full_nd_ncand"] = float(np.mean([x["full_nd_ncand"] for x in sel]))
        out[s] = res
        print(f"split {s}")
        for grp, d in res.items():
            print(f"  {grp:<5} n={d['n']}  " + "  ".join(f"{k} {v['cover@0.5']}" for k, v in d.items() if isinstance(v, dict)))
    (O / "explore_dx.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
