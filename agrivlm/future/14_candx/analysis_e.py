"""Plan 14, Addendum E analysis: fine-tuning on the new diseases only ("after", seq_s0) vs the fold's SFT model before
it ("before", base_s0) and vs CanDx (full memory, seed 0). Endpoints as fixed in README Addendum E.

  python future/14_candx/analysis_e.py > outputs/f14e/analysis.txt
Environment as in analysis.py (F14_IN, F14_DATA); outputs of E under $F14_IN/outputs/f14e.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402  (sets up paper_numbers and the agrivlm imports)

E = A.IN / "outputs/f14e"


def vqa_scores(path, gt):
    """Official per-question scores in ``gt`` order, or None when the file is missing or incomplete."""
    if not Path(path).exists():
        return None
    m = {p["question_id"]: p for p in A.load_predictions(path)}
    if any(g["question_id"] not in m for g in gt):
        return None
    return np.array([i["score"] for i in A.score_official(gt, [m[g["question_id"]] for g in gt])[1]], float)


def naming(path, items, golds):
    """{item_id: 1.0/0.0 correct (max official F1 >= 0.5)} for one items file, or None."""
    rows = A.jl(path)
    if rows is None:
        return None
    return {r["item_id"]: float(A.max_f1(r.get("answer", ""), golds(items[r["item_id"]]["category"])) >= A.MATCH)
            for r in rows if r["item_id"] in items}


def ci(d):
    lo, hi = A.boot_ci(d)
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def test(label, x, y):
    d = x - y
    print(f"  {label:<46} {100 * x.mean():5.1f} vs {100 * y.mean():5.1f}  diff {100 * d.mean():+5.1f} {ci(d)} "
          f"p {A.fmt_p(A.paired_p(x, y))} (n {x.size})")
    return {"a": 100 * float(x.mean()), "b": 100 * float(y.mean()), "diff": 100 * float(d.mean()),
            "p": A.paired_p(x, y), "n": int(x.size)}


def main():
    D = A.Dx()
    qf = A.DATA / "vqa/agri_llava_vqa_test_question.jsonl"
    af = A.DATA / "vqa/agri_llava_vqa_test_answer.json"
    gt = A.load_vqa_bench(qf, af)
    closed = np.array([g["answer_type"] == "CLOSED" for g in gt])
    cats = np.array([g["category"] for g in gt])
    files = {"before": ("f14e", "base_s0"), "after": ("f14e", "seq_s0"), "CanDx": ("f14", "candx_s0"),
             "SFT (pre-registered run)": ("f14", "sft_s0")}
    vctx = {"before": "none", "after": "none", "CanDx": "full_candx", "SFT (pre-registered run)": "none"}
    ictx = {"before": "none", "after": "none", "CanDx": "full_candx", "SFT (pre-registered run)": "none"}
    print("== E. fine-tune on the new diseases only (seed 0, folds pooled) ==")
    V = {k: {"novel": [], "seen": []} for k in files}       # per group: list of (scores, closed) per fold
    N = {k: {"novel": {}, "seen": {}} for k in files}
    folds_done = []
    for k in range(len(D.folds)):
        s = f"fold{k}"
        held = set(D.folds[k])
        sc = {lab: vqa_scores(A.IN / f"outputs/{root}/{s}/{stem}_vqa_{vctx[lab]}.jsonl", gt)
              for lab, (root, stem) in files.items()}
        nm = {lab: naming(A.IN / f"outputs/{root}/{s}/{stem}_items_{ictx[lab]}.jsonl", D.items.get(s, {}), D.golds)
              for lab, (root, stem) in files.items()}
        if any(v is None for v in sc.values()) or any(v is None for v in nm.values()):
            print(f"  {s}: incomplete, skipped")
            continue
        folds_done.append(s)
        nov = np.isin(cats, list(held))
        for lab in files:
            V[lab]["novel"].append((sc[lab][nov], closed[nov]))
            V[lab]["seen"].append((sc[lab][~nov], closed[~nov]))
            for i, r in D.items[s].items():
                if i in nm[lab] and r.get("role") in ("novel", "seen"):
                    N[lab][r["role"]][(s, i)] = nm[lab][i]
    if not folds_done:
        print("  no complete fold")
        return
    print(f"  folds: {', '.join(folds_done)}")

    def cat(lab, grp, want_closed):
        x = np.concatenate([v[0][v[1] == want_closed] for v in V[lab][grp]])
        return x

    def nam(lab, grp, keys):
        return np.array([N[lab][grp][key] for key in keys])

    out = {}
    print("  VQA-Bench (official scores)")
    for grp in ("novel", "seen"):
        for lab in files:
            print(f"    {grp:5s} {lab:<26} closed {100 * cat(lab, grp, True).mean():5.1f}  "
                  f"open {100 * cat(lab, grp, False).mean():5.1f}")
    print("  naming (image level)")
    for grp in ("novel", "seen"):
        keys = sorted(set.intersection(*(set(N[lab][grp]) for lab in files)))
        for lab in files:
            print(f"    {grp:5s} {lab:<26} {100 * nam(lab, grp, keys).mean():5.1f} (n {len(keys)})")
    print("  tests")
    out["E1_seen_open"] = test("E1 seen open F1: after vs before", cat("after", "seen", False), cat("before", "seen", False))
    out["E1_seen_closed"] = test("E1 seen closed: after vs before", cat("after", "seen", True), cat("before", "seen", True))
    out["E2_novel_open"] = test("E2 novel open F1: after vs CanDx", cat("after", "novel", False), cat("CanDx", "novel", False))
    kn = sorted(set(N["after"]["novel"]) & set(N["CanDx"]["novel"]))
    out["E2_novel_naming"] = test("E2 novel naming: after vs CanDx", nam("after", "novel", kn), nam("CanDx", "novel", kn))
    ks = sorted(set(N["after"]["seen"]) & set(N["before"]["seen"]) & set(N["CanDx"]["seen"]))
    out["E3_seen_naming"] = test("E3 seen naming: after vs before", nam("after", "seen", ks), nam("before", "seen", ks))
    out["E3_seen_open_vs_candx"] = test("E3 seen open F1: after vs CanDx", cat("after", "seen", False),
                                        cat("CanDx", "seen", False))
    test("check: novel open F1, after vs before", cat("after", "novel", False), cat("before", "novel", False))
    test("check: before vs pre-registered SFT (reproduction)", cat("before", "seen", False),
         cat("SFT (pre-registered run)", "seen", False))
    viable = (out["E2_novel_open"]["diff"] > 0 or out["E2_novel_open"]["p"] >= 0.05) and \
             (out["E1_seen_open"]["diff"] > -2 or out["E1_seen_open"]["p"] >= 0.05)
    print(f"  pre-registered reading: fine-tuning on the new data alone is "
          f"{'a viable alternative (claim narrows)' if viable else 'NOT a free alternative (forgetting or weaker learning)'}")
    (E / "summary.json").write_text(A.json.dumps({"folds": folds_done, "tests": out, "viable_alternative": viable},
                                                 indent=1))


if __name__ == "__main__":
    main()
