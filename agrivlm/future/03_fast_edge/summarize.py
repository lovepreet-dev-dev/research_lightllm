"""Plan 03 table: CPU latency vs accuracy per configuration (plus the GPU reference)."""
import json
from pathlib import Path

import numpy as np

from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import load_predictions, score_official


def acc(path, gt):
    items = score_official(gt, load_predictions(path))[1]
    s = np.array([i["score"] for i in items]); c = np.array([i["answer_type"] == "CLOSED" for i in items])
    return 100 * s[c].mean(), 100 * s[~c].mean()


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    rows, res = [], {}
    ref = acc("outputs/e4c/gkd_rkl_cb_s0.jsonl", gt)
    gpu = json.loads(Path("outputs/e6/student_bf16_gpu.json").read_text())
    rows.append(f"GPU reference (BF16, 4 tiles) & {gpu['latency_p50_s']:.2f} & {gpu['peak_mem_gib']:.2f} & {ref[0]:.1f} & {ref[1]:.1f} \\\\")
    for c, lab in (("fp32_t4", "CPU FP32, 4 tiles"), ("fp32_t1", "CPU FP32, 1 tile"),
                   ("int8_t4", "CPU int8, 4 tiles"), ("int8_t1", "CPU int8, 1 tile")):
        lp, pp = Path(f"outputs/f03/{c}_latency.json"), Path(f"outputs/f03/{c}_preds.jsonl")
        if not (lp.exists() and pp.exists()):
            continue
        lat = json.loads(lp.read_text()); a = acc(pp, gt)
        res[c] = {"p50_s": lat["latency_p50_s"], "p95_s": lat["latency_p95_s"], "rss_gib": lat["peak_mem_gib"],
                  "closed": a[0], "open": a[1]}
        rows.append(f"{lab} & {lat['latency_p50_s']:.2f} & {lat['peak_mem_gib']:.2f} & {a[0]:.1f} & {a[1]:.1f} \\\\")
    tab = ["\\begin{tabular}{lcccc}", "\\toprule", "Setting & p50 latency (s) & Peak mem.\\ (GiB) & Closed & Open F1 \\\\",
           "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    Path("outputs/f03/tab_edge.tex").write_text("\n".join(tab) + "\n")
    Path("outputs/f03/summary.json").write_text(json.dumps(res, indent=1))
    print("\n".join(tab))


if __name__ == "__main__":
    main()
