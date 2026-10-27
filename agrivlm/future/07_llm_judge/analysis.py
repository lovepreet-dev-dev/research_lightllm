"""Plan 07 analysis: judge validity, judged open accuracy per model family, and the key comparisons."""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from paper_numbers import paired_p, spearman  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402
from agrivlm.eval.agri_vqa import load_predictions, score_official  # noqa: E402


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    J = {Path(f).name.removesuffix(".judge.jsonl"): np.array([json.loads(l)["p_correct"] for l in open(f)])
         for f in glob.glob("outputs/f07/*.judge.jsonl")}
    out = {"controls": {k: float((J[k] > 0.5).mean()) for k in ("control_reference", "control_shuffled") if k in J}}
    fam = defaultdict(list); f1 = defaultdict(list); em = defaultdict(list)
    for k, p in J.items():
        if k.startswith("control"):
            continue
        src = "outputs/" + k.replace("__", "/") + ".jsonl"
        items = [i for i in score_official(gt, load_predictions(src))[1] if i["answer_type"] == "OPEN"]
        name = re.sub(r"_s\d+", "", k.split("__")[-1])          # drop the seed
        family = f"wise_{name.split('_a0.5')[0]}" if "_a0.5_vqa" in name else name
        fam[family].append(p > 0.5); f1[family].append(np.array([i["f1"] for i in items])); em[family].append(np.array([i["exact_match"] for i in items]))
    allp = np.concatenate([np.concatenate(v).astype(float) for v in fam.values()])
    allf = np.concatenate([np.concatenate(v) for v in f1.values()])
    alle = np.concatenate([np.concatenate(v) for v in em.values()])
    sub = np.random.default_rng(0).choice(len(allp), min(4000, len(allp)), replace=False)
    out["validity"] = {"judged_correct_when_exact_match": float(allp[alle == 1].mean()) if (alle == 1).any() else None,
                       "spearman_judge_vs_f1": spearman(allp[sub], allf[sub], n_perm=200)[0]}
    rows = {}
    for k in sorted(fam):
        acc = [100 * v.mean() for v in fam[k]]; f = [100 * v.mean() for v in f1[k]]
        rows[k] = {"judge_acc": acc, "token_f1": f, "n": len(acc), "avg_item": np.mean([v.astype(float) for v in fam[k]], 0)}
    comp = {}
    for a, b in (("gkd_rkl_cb", "sft"), ("rkl_cb", "sft"), ("rkl", "sft"), ("lora", "sft"), ("teacher", "gkd_rkl_cb"), ("sft", "zs_internvl3_1b")):
        if a in rows and b in rows:
            comp[f"{a} vs {b}"] = paired_p(rows[a]["avg_item"], rows[b]["avg_item"])
    out["p"] = comp
    out["models"] = {k: {kk: vv for kk, vv in v.items() if kk != "avg_item"} for k, v in rows.items()}
    fmt = lambda v: f"{np.mean(v):.1f}" + (f" $\\pm$ {np.std(v, ddof=1):.1f}" if len(v) > 1 else "")
    tab = ["\\begin{tabular}{lccc}", "\\toprule", "Model (open questions) & Seeds & Token F1 & LLM-judge accuracy \\\\", "\\midrule"]
    for k, v in rows.items():
        tab.append(f"{k.replace('_', ' ')} & {v['n']} & {fmt(v['token_f1'])} & {fmt(v['judge_acc'])} \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    Path("outputs/f07/tab_judge.tex").write_text("\n".join(tab) + "\n")
    Path("outputs/f07/judge.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("controls", "validity", "p")}, indent=1, default=float)); print("\n".join(tab))


if __name__ == "__main__":
    main()
