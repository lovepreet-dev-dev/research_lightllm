"""Stage 3 (cpuq): best stronger-student config vs SFT baseline on test, plus the 30% cascade."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from escalation import confidences  # noqa: E402
from paper_numbers import Runs, ms, paired_p  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402


def cascade30(runs, teacher_s, gt):
    types = [g["answer_type"] for g in gt]
    sys_items = []
    for r in runs:
        c = confidences(r["pred"], types)["type_aware"]
        esc = np.zeros(len(c), bool); esc[np.argsort(c, kind="stable")[: round(0.3 * len(c))]] = True
        sys_items.append(np.where(esc, teacher_s, r["score"]))
    return np.mean(sys_items, 0)


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    R = Runs(gt); closed = R.closed
    best = json.loads(Path("outputs/f01_val/best.json").read_text())["best"]
    new, base = R.load(f"outputs/f01_test/{best}_s[0-9].jsonl"), R.load("outputs/e4/sft_s[0-9].jsonl")
    teacher = R.load("outputs/e2/teacher.jsonl")[0]["score"]
    mn, mb = R.metrics(new), R.metrics(base)
    out = {"best": best,
           "new": {"closed": mn["closed"], "open": mn["open"], "vqa": 100 * float(mn["avg_item"].mean())},
           "sft": {"closed": mb["closed"], "open": mb["open"], "vqa": 100 * float(mb["avg_item"].mean())},
           "p_closed": paired_p(mn["avg_item"][closed], mb["avg_item"][closed]),
           "p_open": paired_p(mn["avg_item"][~closed], mb["avg_item"][~closed])}
    c_new, c_base = cascade30(new, teacher, gt), cascade30(base, teacher, gt)
    out["cascade30"] = {"new": 100 * float(c_new.mean()), "sft": 100 * float(c_base.mean()), "teacher": 100 * float(teacher.mean()),
                        "p_new_vs_teacher": paired_p(c_new, teacher), "p_new_vs_sft_cascade": paired_p(c_new, c_base)}
    Path("outputs/f01_test/compare.json").write_text(json.dumps(out, indent=1))
    print(f"best config: {best}")
    print(f"closed  new {ms(mn['closed'])}  vs SFT {ms(mb['closed'])}  p={out['p_closed']:.3f}")
    print(f"open F1 new {ms(mn['open'])}  vs SFT {ms(mb['open'])}  p={out['p_open']:.3f}")
    print("cascade@30%:", json.dumps(out["cascade30"]))


if __name__ == "__main__":
    main()
