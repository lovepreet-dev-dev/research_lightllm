"""Plan 09 analysis (cpuq): held-out-category results for split 0 (E4b, in the paper) and replication
splits 1-2. Per split: seen / held-out closed acc and open F1 for teacher, SFT, on-policy RKL+CB, paired
bootstrap p (ours vs SFT), and how well student confidence flags held-out questions (AUROC).
Pooled test: per question, the ours-minus-SFT score difference averaged over the splits in which that
question is seen (or held out), bootstrapped over questions (the resampling unit stays the question).

Writes outputs/f09/summary.json and outputs/f09/tab_heldout_splits.tex. Splits whose runs are missing are skipped.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from escalation import confidences  # noqa: E402
from paper_numbers import Runs, auroc, fmt_p, ms, paired_p  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402

ROOT = Path("~/data/agri_llava").expanduser()
SPLITS = {0: ("outputs/e4b", ROOT / "heldout_categories.json"),
          1: ("outputs/f09/split1", ROOT / "heldout_categories_split1.json"),
          2: ("outputs/f09/split2", ROOT / "heldout_categories_split2.json")}


def main() -> None:
    gt = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    R = Runs(gt); closed = R.closed
    cats = np.array([g["category"] for g in gt]); types = [g["answer_type"] for g in gt]
    out, tab = {"splits": {}}, []
    deltas = {"seen": [], "unseen": []}          # per split: (mask, per-question ours - sft)
    for k, (d, hf) in SPLITS.items():
        if not hf.exists() or len(glob.glob(f"{d}/gkd_rkl_cb_s[0-9].jsonl")) < 3 or len(glob.glob(f"{d}/sft_s[0-9].jsonl")) < 3:
            print(f"split {k}: incomplete, skipped"); continue
        held = set(json.loads(hf.read_text())); unseen = np.isin(cats, list(held))
        runs = {"teacher": R.load(f"{d}/teacher.jsonl"), "sft": R.load(f"{d}/sft_s[0-9].jsonl"),
                "ours": R.load(f"{d}/gkd_rkl_cb_s[0-9].jsonl")}
        res = {"n_heldout_categories": len(held), "n_unseen_questions": int(unseen.sum())}
        for name, rr in runs.items():
            s, u = R.metrics(rr, ~unseen), R.metrics(rr, unseen)
            res[name] = {"seen_closed": s["closed"], "seen_open": s["open"], "unseen_closed": u["closed"], "unseen_open": u["open"]}
            if name != "teacher":
                res[name]["unseen_auroc"] = [auroc(1 - confidences(r["pred"], types)["type_aware"], unseen) for r in rr]
            lab = {"teacher": "Teacher (LoRA)", "sft": "Student SFT", "ours": "On-policy RKL + CB"}[name]
            tab.append(f"{k} & {lab} & {ms(s['closed'])} & {ms(s['open'])} & {ms(u['closed'])} & {ms(u['open'])} \\\\")
        a_o, a_s = R.metrics(runs["ours"])["avg_item"], R.metrics(runs["sft"])["avg_item"]
        res["p"] = {g: {t: paired_p(a_o[m & tm], a_s[m & tm]) for t, tm in [("closed", closed), ("open", ~closed)]}
                    for g, m in [("seen", ~unseen), ("unseen", unseen)]}
        tab.append(f"{k} & $p$ (ours vs.\\ SFT) & {fmt_p(res['p']['seen']['closed'])} & {fmt_p(res['p']['seen']['open'])} & "
                   f"{fmt_p(res['p']['unseen']['closed'])} & {fmt_p(res['p']['unseen']['open'])} \\\\ \\midrule")
        deltas["seen"].append((~unseen, a_o - a_s)); deltas["unseen"].append((unseen, a_o - a_s))
        out["splits"][k] = res
        print(f"split {k}: seen ours-sft closed {np.mean(res['ours']['seen_closed']) - np.mean(res['sft']['seen_closed']):+.1f} "
              f"(p {fmt_p(res['p']['seen']['closed'])}), open {np.mean(res['ours']['seen_open']) - np.mean(res['sft']['seen_open']):+.1f} "
              f"(p {fmt_p(res['p']['seen']['open'])}); unseen AUROC sft {np.mean(res['sft']['unseen_auroc']):.2f}")
    pooled = {}
    for g, lst in deltas.items():
        if len(lst) < 2:
            continue
        num = sum(np.where(m, dd, 0.0) for m, dd in lst); cnt = sum(m.astype(float) for m, _ in lst)
        has = cnt > 0; avg = np.where(has, num / np.maximum(cnt, 1), 0.0)
        pooled[g] = {t: {"delta": float(100 * avg[has & tm].mean()), "p": paired_p(avg[has & tm], np.zeros((has & tm).sum())),
                         "n_questions": int((has & tm).sum())} for t, tm in [("closed", closed), ("open", ~closed)]}
    out["pooled"] = pooled; out["n_splits"] = len(out["splits"])
    Path("outputs/f09").mkdir(parents=True, exist_ok=True)
    Path("outputs/f09/summary.json").write_text(json.dumps(out, indent=1))
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{Seen categories} & \\multicolumn{2}{c}{Held-out categories} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Split & Model & Closed & Open F1 & Closed & Open F1 \\\\", "\\midrule",
             *tab]
    if pooled:
        lines.append("Pooled & ours $-$ SFT, $\\Delta$ ($p$) & " + " & ".join(
            f"{pooled[g][t]['delta']:+.1f} ({fmt_p(pooled[g][t]['p'])})" for g in ("seen", "unseen") for t in ("closed", "open")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path("outputs/f09/tab_heldout_splits.tex").write_text("\n".join(lines) + "\n")
    print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
