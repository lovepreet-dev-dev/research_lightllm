"""Plan 05 analysis: in-domain (VQA-Bench) vs out-of-domain (AgMMU) trade-off along α."""
import json
from pathlib import Path

import numpy as np

from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import load_predictions, score_official


def vqa(path, gt):
    items = score_official(gt, load_predictions(path))[1]
    s = np.array([i["score"] for i in items]); c = np.array([i["answer_type"] == "CLOSED" for i in items])
    return 100 * s[c].mean(), 100 * s[~c].mean()


def agm(path):
    rows = [json.loads(l) for l in open(path)]
    return 100 * np.mean([r["correct"] for r in rows])


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    ends = {"sft": ("outputs/e4/sft_s0.jsonl", "outputs/f04/sft_s0.jsonl"),
            "ours": ("outputs/e4c/gkd_rkl_cb_s0.jsonl", "outputs/f04/ours_s0.jsonl")}
    zs = ("outputs/e1/zs_internvl3_1b.jsonl", "outputs/f04/zs_internvl3_1b.jsonl")
    res = {}
    for m, (v1, a1) in ends.items():
        pts = []
        for a, (pv, pa) in [(0.0, zs)] + [(x, (f"outputs/f05/{m}_a{x}_vqa.jsonl", f"outputs/f05/{m}_a{x}_agmmu.jsonl")) for x in (0.25, 0.5, 0.75)] + [(1.0, (v1, a1))]:
            if Path(pv).exists() and Path(pa).exists():
                c, o = vqa(pv, gt)
                pts.append({"alpha": a, "closed": c, "open": o, "agmmu": agm(pa)})
        res[m] = pts
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m, lab in (("sft", "SFT student"), ("ours", "on-policy KD student")):
        xs, ys = [p["open"] for p in res[m]], [p["agmmu"] for p in res[m]]
        ax.plot(xs, ys, "-o", ms=3, label=lab)
        for p in res[m]:
            ax.annotate(f"α={p['alpha']:g}", (p["open"], p["agmmu"]), fontsize=5, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("VQA-Bench open F1 (in-domain)"); ax.set_ylabel("AgMMU accuracy (%)"); ax.legend(fontsize=6); ax.grid(alpha=0.3)
    od = Path("outputs/f05"); od.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(od / "fig_wise.pdf")
    tab = ["\\begin{tabular}{llccc}", "\\toprule", "Student & $\\alpha$ & VQA closed & VQA open F1 & AgMMU acc. \\\\", "\\midrule"]
    for m, lab in (("sft", "SFT"), ("ours", "On-policy KD")):
        for i, p in enumerate(res[m]):
            tab.append(f"{lab if i == 0 else ''} & {p['alpha']:g} & {p['closed']:.1f} & {p['open']:.1f} & {p['agmmu']:.1f} \\\\")
        tab.append("\\midrule" if m == "sft" else "\\bottomrule")
    tab.append("\\end{tabular}")
    (od / "tab_wise.tex").write_text("\n".join(tab) + "\n")
    (od / "wise.json").write_text(json.dumps(res, indent=1))
    print("\n".join(tab))


if __name__ == "__main__":
    main()
