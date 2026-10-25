"""Plan 04 analysis: AgMMU accuracy, per-topic breakdown, paired tests and student->teacher cascade."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from paper_numbers import ci, paired_p  # noqa: E402

from agrivlm.eval.selective import auroc  # noqa: E402

NAMES = {"zs_internvl3_1b": "InternVL3-1B (zero-shot)", "sft_s0": "Student SFT (Agri-LLaVA)",
         "ours_s0": "Student on-policy KD + CB", "vis_s0": "Student SFT, unfrozen vision",
         "zs_qwen7b": "Qwen2.5-VL-7B (zero-shot)", "teacher": "Teacher (7B + LoRA)"}


def load(k):
    rows = [json.loads(l) for l in open(f"outputs/f04/{k}.jsonl")]
    return {"correct": np.array([r["correct"] for r in rows], float), "conf": np.array([r["conf"] for r in rows]),
            "qtype": np.array([r["qtype"] for r in rows])}


def main() -> None:
    R = {k: load(k) for k in NAMES if Path(f"outputs/f04/{k}.jsonl").exists()}
    out = {"n": int(len(next(iter(R.values()))["correct"])), "models": {}}
    qtypes = sorted(set(next(iter(R.values()))["qtype"]))
    for k, r in R.items():
        out["models"][k] = {"acc": 100 * r["correct"].mean(), "ci": [100 * x for x in ci(r["correct"])],
                            "by_qtype": {t: 100 * r["correct"][r["qtype"] == t].mean() for t in qtypes},
                            "error_auroc": auroc(1 - r["conf"], r["correct"] < 0.5)}
    pairs = [("sft_s0", "zs_internvl3_1b"), ("ours_s0", "zs_internvl3_1b"), ("ours_s0", "sft_s0"),
             ("vis_s0", "sft_s0"), ("teacher", "zs_qwen7b"), ("teacher", "ours_s0")]
    out["paired_p"] = {f"{a} vs {b}": paired_p(R[a]["correct"], R[b]["correct"]) for a, b in pairs if a in R and b in R}
    casc = {}
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); rates = np.linspace(0, 1, 21)
    for edge, cloud in (("ours_s0", "teacher"), ("ours_s0", "zs_qwen7b"), ("zs_internvl3_1b", "zs_qwen7b")):
        if edge not in R or cloud not in R:
            continue
        s, t, c = R[edge]["correct"], R[cloud]["correct"], R[edge]["conf"]
        order = np.argsort(c, kind="stable")
        def at(r):
            esc = np.zeros(len(s), bool); esc[order[: round(r * len(s))]] = True
            return np.where(esc, t, s)
        casc[f"{edge}->{cloud}"] = {str(r): {"cascade": 100 * at(r).mean(), "random": 100 * ((1 - r) * s.mean() + r * t.mean()),
                                             "p_vs_cloud": paired_p(at(r), t)} for r in (0.1, 0.2, 0.3, 0.5)}
        casc[f"{edge}->{cloud}"]["edge"], casc[f"{edge}->{cloud}"]["cloud"] = 100 * s.mean(), 100 * t.mean()
        ax.plot(rates, [100 * at(r).mean() for r in rates], "-o", ms=2, label=f"{edge} → {cloud}")
    out["cascade"] = casc
    ax.set_xlabel("fraction escalated"); ax.set_ylabel("AgMMU MCQ accuracy (%)"); ax.legend(fontsize=5); ax.grid(alpha=0.3)
    od = Path("outputs/f04"); fig.tight_layout(); fig.savefig(od / "fig_agmmu_cascade.pdf")
    short = {t: t.split()[0].split("/")[0][:8] for t in qtypes}
    tab = ["\\begin{tabular}{l" + "c" * (len(qtypes) + 1) + "}", "\\toprule",
           "Model & All & " + " & ".join(short[t] for t in qtypes) + " \\\\", "\\midrule"]
    for k, m in out["models"].items():
        tab.append(f"{NAMES[k]} & {m['acc']:.1f} & " + " & ".join(f"{m['by_qtype'][t]:.1f}" for t in qtypes) + " \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    (od / "tab_agmmu.tex").write_text("\n".join(tab) + "\n")
    (od / "agmmu.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
