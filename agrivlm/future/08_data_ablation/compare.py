"""Stage 3: training-data ablation vs the reference SFT students (VQA train + instruction data).

Writes outputs/f08/ablation.json and outputs/f08/tab_data.tex. Prior-work numbers are those reported in
Farm-LightSeek (Table III), as in the paper.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from paper_numbers import Runs, fmt_p, ms, paired_p  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402

REPORTED = [("Farm-LightSeek (reported)", 85.9, 28.7), ("Agri-LLaVA-7B (reported)", 89.3, 30.8)]


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    R = Runs(gt); closed = R.closed
    ref = R.load("outputs/e4/sft_s[0-9].jsonl"); mr = R.metrics(ref)
    n = json.loads(Path("outputs/f08_val/best.json").read_text())["best_epochs"]
    rows = [("vqa_e2", "VQA train only, 2 epochs")]
    if n != 2:
        rows.append((f"vqa_e{n}", f"VQA train only, {n} epochs (chosen on validation)"))
    rows.append(("inst_e2", "Instruction data only, 2 epochs"))

    out = {"reference": {"closed": mr["closed"], "open": mr["open"]}, "vqa_epochs_on_val": n, "runs": {}}
    tab = ["\\begin{tabular}{lccccc}", "\\toprule",
           "Training data (InternVL3-1B, SFT) & Seeds & Closed & Open F1 & $p$ vs.\\ full (closed / open) \\\\",
           "\\midrule"]
    for name, cl, op in REPORTED:
        tab.append(f"{name} & -- & {cl} & {op} & \\\\")
    tab.append("\\midrule")
    tab.append(f"VQA train + instruction (full, paper) & {mr['n']} & {ms(mr['closed'])} & {ms(mr['open'])} & \\\\")
    for key, label in rows:
        runs = R.load(f"outputs/f08/{key}_s[0-9].jsonl"); m = R.metrics(runs)
        pc = paired_p(m["avg_item"][closed], mr["avg_item"][closed])
        po = paired_p(m["avg_item"][~closed], mr["avg_item"][~closed])
        out["runs"][key] = {"label": label, "n": m["n"], "closed": m["closed"], "open": m["open"],
                            "closed_mean": float(np.mean(m["closed"])), "open_mean": float(np.mean(m["open"])),
                            "p_closed_vs_full": pc, "p_open_vs_full": po}
        tab.append(f"{label} & {m['n']} & {ms(m['closed'])} & {ms(m['open'])} & {fmt_p(pc)} / {fmt_p(po)} \\\\")
        print(f"{label:<48} closed {ms(m['closed'])}  open {ms(m['open'])}  p vs full {fmt_p(pc)} / {fmt_p(po)}")
    tab += ["\\bottomrule", "\\end{tabular}"]
    print(f"{'Full (VQA + instruction), reference':<48} closed {ms(mr['closed'])}  open {ms(mr['open'])}")
    Path("outputs/f08").mkdir(exist_ok=True)
    Path("outputs/f08/ablation.json").write_text(json.dumps(out, indent=1, default=float))
    Path("outputs/f08/tab_data.tex").write_text("\n".join(tab) + "\n")


if __name__ == "__main__":
    main()
