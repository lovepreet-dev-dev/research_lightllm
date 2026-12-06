"""Plan 12 analysis (CPU): every paper-1 model with and without RAG on VQA-Bench test (same checkpoints),
paired bootstrap over questions on seed-averaged scores; cross-comparisons (retrieval instead of training,
big model + retrieval vs small trained student); near-duplicate check; retrieval precision (share of
questions whose top retrieved VQA image has the query's category); inference-time cost.
Writes outputs/f12/summary.json and outputs/f12/tab_rag.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from paper_numbers import Runs, fmt_p, ms, paired_p  # noqa: E402

from agrivlm.data import category_from_image, load_vqa_bench  # noqa: E402

O = Path("outputs/f12")
ROWS = [  # key, label, params, no-RAG files, RAG files
    ("zs1b", "InternVL3-1B zero-shot", "0.9B", ["outputs/e1/zs_internvl3_1b.jsonl"], [f"{O}/zs1b_rag.jsonl"]),
    ("sft", "Student SFT (fine-tuning)", "0.9B", ["outputs/e4/sft_s0.jsonl", "outputs/f06/sft_s1.jsonl", "outputs/f06/sft_s2.jsonl"],
     [f"{O}/sft_s{s}_rag.jsonl" for s in range(3)]),
    ("ours", "Student SFT + on-policy KD", "0.9B",
     ["outputs/e4c/gkd_rkl_cb_s0.jsonl", "outputs/f06/ours_s1.jsonl", "outputs/f06/ours_s2.jsonl"],
     [f"{O}/ours_s{s}_rag.jsonl" for s in range(3)]),
    ("wise", "\\quad + WiSE-FT $\\alpha$=0.5 (deployed)", "0.9B",
     [f"outputs/f06/wise/ours_s{s}_a0.5_vqa.jsonl" for s in range(3)], [f"{O}/wise_s{s}_rag.jsonl" for s in range(3)]),
    ("raft", "Student RAFT (fine-tuned with retrieval)", "0.9B", [f"{O}/raft_s{s}_norag.jsonl" for s in range(3)],
     [f"{O}/raft_s{s}_rag.jsonl" for s in range(3)]),
    ("zs7b", "Qwen2.5-VL-7B zero-shot", "8.3B", ["outputs/e1/zs_qwen25vl_7b.jsonl"], [f"{O}/zs7b_rag.jsonl"]),
    ("teacher", "Teacher (7B + LoRA)", "8.3B", ["outputs/e2/teacher.jsonl"], [f"{O}/teacher_rag.jsonl"]),
]


def secs(files):
    v = [json.loads(Path(f + ".meta.json").read_text())["seconds"] for f in files if Path(f + ".meta.json").exists()]
    return float(np.mean(v)) if v else None


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    R = Runs(gt); closed = R.closed
    load = lambda fs: [x for f in fs for x in R.load(f)]  # noqa: E731
    best = json.loads(Path("outputs/f12_val/best.json").read_text())
    out = {"chosen_config": best["best"], "val_grid": best["results"], "rows": {}}
    tab = ["\\begin{tabular}{llcccccc}", "\\toprule",
           " & & \\multicolumn{2}{c}{No retrieval} & \\multicolumn{2}{c}{+ RAG (same data)} & \\multicolumn{2}{c}{$p$ RAG vs.\\ none} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
           "Model & Params & Closed & Open F1 & Closed & Open F1 & Closed & Open \\\\", "\\midrule"]
    met = {}
    for key, label, par, f0, f1 in ROWS:
        try:
            r0, r1 = load(f0), load(f1)
        except FileNotFoundError as e:
            print(f"{key}: missing {e}"); continue
        m0, m1 = R.metrics(r0), R.metrics(r1); met[key] = (m0, m1)
        pc = paired_p(m1["avg_item"][closed], m0["avg_item"][closed]); po = paired_p(m1["avg_item"][~closed], m0["avg_item"][~closed])
        out["rows"][key] = {"label": label, "seeds": m1["n"], "none": {"closed": m0["closed"], "open": m0["open"]},
                            "rag": {"closed": m1["closed"], "open": m1["open"]}, "p_closed": pc, "p_open": po,
                            "sec_none": secs(f0), "sec_rag": secs(f1)}
        tab.append(f"{label} & {par} & {ms(m0['closed'])} & {ms(m0['open'])} & {ms(m1['closed'])} & {ms(m1['open'])} & {fmt_p(pc)} & {fmt_p(po)} \\\\")
        print(f"{label:<40} none {np.mean(m0['closed']):.1f}/{np.mean(m0['open']):.1f}  RAG {np.mean(m1['closed']):.1f}/{np.mean(m1['open']):.1f}"
              f"  p {fmt_p(pc)}/{fmt_p(po)}")
    tab += ["\\bottomrule", "\\end{tabular}"]
    cross = {}
    def cmp(name, a, b):   # a, b: per-question seed-averaged scores
        cross[name] = {"closed": {"delta": float(100 * (a[closed].mean() - b[closed].mean())), "p": paired_p(a[closed], b[closed])},
                       "open": {"delta": float(100 * (a[~closed].mean() - b[~closed].mean())), "p": paired_p(a[~closed], b[~closed])}}
    if "zs1b" in met and "sft" in met:
        cmp("zs1b_rag_vs_sft", met["zs1b"][1]["avg_item"], met["sft"][0]["avg_item"])
    if "zs7b" in met and "ours" in met:
        cmp("zs7b_rag_vs_ours", met["zs7b"][1]["avg_item"], met["ours"][0]["avg_item"])
        cmp("zs7b_rag_vs_wise", met["zs7b"][1]["avg_item"], met["wise"][0]["avg_item"]) if "wise" in met else None
    if "ours" in met and "sft" in met:
        cmp("ours_rag_vs_sft_rag", met["ours"][1]["avg_item"], met["sft"][1]["avg_item"])
    if "raft" in met:
        for ref in ("sft", "ours"):
            if ref in met:
                cmp(f"raft_rag_vs_{ref}", met["raft"][1]["avg_item"], met[ref][0]["avg_item"])
                cmp(f"raft_rag_vs_{ref}_rag", met["raft"][1]["avg_item"], met[ref][1]["avg_item"])
        fs = [f"outputs/f12/raft_s{s}_agmmu.jsonl" for s in range(3)]
        if all(Path(f).exists() for f in fs):
            out["raft_agmmu"] = [100 * np.mean([json.loads(l)["correct"] for l in open(f)]) for f in fs]
    out["cross"] = cross
    nd = {}
    for key in ("zs1b", "sft", "ours", "raft"):
        fs = [f.replace("_rag.jsonl", "_rag_nd.jsonl") for f in dict((r[0], r[4]) for r in ROWS)[key]]
        try:
            a, b = R.metrics(load(fs)), met[key][1]
        except (FileNotFoundError, KeyError):
            continue
        nd[key] = {"closed": a["closed"], "open": a["open"],
                   "p_vs_rag_closed": paired_p(a["avg_item"][closed], b["avg_item"][closed]),
                   "p_vs_rag_open": paired_p(a["avg_item"][~closed], b["avg_item"][~closed])}
    out["near_dup_removed"] = nd
    rf = O / "rag" / f"test_{best['best']}.jsonl"
    ret = [json.loads(l) for l in rf.read_text().splitlines() if l.strip()]
    cat = {g["question_id"]: g["category"] for g in gt}
    top_vqa = [next((h for h in x["retrieved"] if h["uid"].startswith("vqa:")), None) for x in ret]
    hit = [category_from_image(h["image"]) == cat[x["question_id"]] for x, h in zip(ret, top_vqa) if h]
    out["retrieval_top_vqa_same_category"] = float(np.mean(hit)) if hit else None
    out["retrieval_stats"] = json.loads((O / "rag" / "stats.json").read_text())
    (O / "summary.json").write_text(json.dumps(out, indent=1))
    (O / "tab_rag.tex").write_text("\n".join(tab) + "\n")
    print(json.dumps({k: out[k] for k in ("chosen_config", "cross", "near_dup_removed", "retrieval_top_vqa_same_category")}, indent=1))


if __name__ == "__main__":
    main()
