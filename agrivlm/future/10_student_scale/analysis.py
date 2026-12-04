"""Plan 10 analysis (CPU): 2B student vs the paper's 0.9B student, same recipe.
VQA-Bench closed acc / open F1 (mean ± sd over 3 seeds, paired bootstrap p vs SFT of the same size) and
AgMMU MCQ accuracy (forgetting) incl. WiSE-FT alpha=0.5. Writes outputs/f10/summary.json and tab_scale.tex.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from paper_numbers import Runs, fmt_p, ms, paired_p  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402

O = Path("outputs/f10")


def agm_acc(files):
    return [100 * np.mean([json.loads(l)["correct"] for l in open(f)]) for f in files]


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    R = Runs(gt); closed = R.closed
    fam = {  # key: (label, size, vqa pattern, agmmu files)
        "zs1b": ("Zero-shot", "0.9B", "outputs/e1/zs_internvl3_1b.jsonl", ["outputs/f04/zs_internvl3_1b.jsonl"]),
        "sft1b": ("SFT", "0.9B", "outputs/e4/sft_s[0-9].jsonl",
                  ["outputs/f04/sft_s0.jsonl", "outputs/f06/wise/sft_s1_a1_agmmu.jsonl", "outputs/f06/wise/sft_s2_a1_agmmu.jsonl"]),
        "rkl1b": ("Offline RKL + CB", "0.9B", "outputs/e4/rkl_cb_s[0-9].jsonl", []),
        "gkd1b": ("On-policy RKL + CB", "0.9B", "outputs/e4c/gkd_rkl_cb_s[0-9].jsonl",
                  ["outputs/f04/ours_s0.jsonl", "outputs/f06/wise/ours_s1_a1_agmmu.jsonl", "outputs/f06/wise/ours_s2_a1_agmmu.jsonl"]),
        "wise1b": ("On-policy + WiSE-FT $\\alpha$=0.5", "0.9B", "outputs/f06/wise/ours_s[0-9]_a0.5_vqa.jsonl",
                   sorted(glob.glob("outputs/f06/wise/ours_s[0-9]_a0.5_agmmu.jsonl"))),
        "zs2b": ("Zero-shot", "2.1B", f"{O}/zs_internvl3_2b.jsonl", [f"{O}/zs_internvl3_2b_agmmu.jsonl"]),
        "sft2b": ("SFT", "2.1B", f"{O}/sft_s[0-9].jsonl", sorted(glob.glob(f"{O}/sft_s[0-9]_agmmu.jsonl"))),
        "rkl2b": ("Offline RKL + CB", "2.1B", f"{O}/rkl_cb_s[0-9].jsonl", sorted(glob.glob(f"{O}/rkl_cb_s[0-9]_agmmu.jsonl"))),
        "gkd2b": ("On-policy RKL + CB", "2.1B", f"{O}/gkd_rkl_cb_s[0-9].jsonl", sorted(glob.glob(f"{O}/gkd_rkl_cb_s[0-9]_agmmu.jsonl"))),
        "wise2b": ("On-policy + WiSE-FT $\\alpha$=0.5", "2.1B", f"{O}/wise/gkd_rkl_cb_s[0-9]_a0.5_vqa.jsonl",
                   sorted(glob.glob(f"{O}/wise/gkd_rkl_cb_s[0-9]_a0.5_agmmu.jsonl"))),
    }
    met, out = {}, {}
    tab = ["\\begin{tabular}{llccccc}", "\\toprule",
           "Student & Training & Seeds & Closed & Open F1 & $p$ vs.\\ SFT (closed / open) & AgMMU \\\\", "\\midrule"]
    for k, (label, size, pat, agf) in fam.items():
        try:
            runs = R.load(pat)
        except FileNotFoundError:
            print(f"{k}: missing, skipped"); continue
        m = met[k] = R.metrics(runs)
        ref = met.get("sft" + k[-2:])
        p = ""
        if ref is not None and not k.startswith(("sft", "zs")) and m["n"] == 3 and ref["n"] == 3:
            pc = paired_p(m["avg_item"][closed], ref["avg_item"][closed]); po = paired_p(m["avg_item"][~closed], ref["avg_item"][~closed])
            p = f"{fmt_p(pc)} / {fmt_p(po)}"
        else:
            pc = po = None
        acc = agm_acc(agf) if agf else []
        out[k] = {"label": label, "size": size, "n": m["n"], "closed": m["closed"], "open": m["open"],
                  "p_closed_vs_sft": pc, "p_open_vs_sft": po, "agmmu": acc}
        tab.append(f"{size} & {label} & {m['n']} & {ms(m['closed'])} & {ms(m['open'])} & {p} & {ms(acc) if acc else '--'} \\\\")
        if k == "wise1b":
            tab.append("\\midrule")
        print(f"{size} {label:<34} closed {np.mean(m['closed']):.1f} open {np.mean(m['open']):.1f} {p:<16} AgMMU "
              f"{np.mean(acc) if acc else float('nan'):.1f}")
    if "sft2b" in met and "sft1b" in met:   # does the larger student help? (paired over questions)
        a, b = met["sft2b"]["avg_item"], met["sft1b"]["avg_item"]
        out["p_sft2b_vs_sft1b"] = {"closed": paired_p(a[closed], b[closed]), "open": paired_p(a[~closed], b[~closed])}
    tab += ["\\bottomrule", "\\end{tabular}"]
    O.mkdir(parents=True, exist_ok=True)
    (O / "tab_scale.tex").write_text("\n".join(tab) + "\n")
    (O / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
