"""Paper tables (Markdown + LaTeX) and figures from experiment outputs (CPU only).

  python scripts/make_paper.py --out paper_assets
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import load_predictions, score_official

PRETTY = {"zs_internvl3_1b": "InternVL3-1B (zero-shot)", "zs_qwen25vl_3b": "Qwen2.5-VL-3B (zero-shot)",
          "zs_qwen25vl_7b": "Qwen2.5-VL-7B (zero-shot)", "teacher": "Qwen2.5-VL-7B + LoRA (teacher)",
          "sft": "Student SFT (CE)", "sft_cb": "Student SFT + CB", "fkl": "KD: FKL", "rkl": "KD: RKL",
          "skl": "KD: SKL", "srkl": "KD: SRKL", "gkd_rkl": "On-policy KD: RKL",
          "sft_2x": "Student SFT (2x steps)"}


def name_of(run: str) -> str:
    base = re.sub(r"_s\d+$", "", run)
    if base in PRETTY:
        return PRETTY[base]
    if base.endswith("_cb") and base[:-3] in PRETTY:
        return PRETTY[base[:-3]] + " + CB"
    return base


def per_item(gt, path):
    pred = load_predictions(path)
    items = score_official(gt[: len(pred)], pred)[1]
    return np.array([i["score"] for i in items]), np.array([i["answer_type"] == "CLOSED" for i in items])


def paired_p(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    """Two-sided paired bootstrap p-value for mean(a) - mean(b) != 0."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, d.size, (n, d.size))
    boots = d[idx].mean(1)
    return float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_assets")
    ap.add_argument("--data", default="~/data/agri_llava/vqa")
    ap.add_argument("--reference", default="sft", help="baseline run family for significance tests")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    root = Path(a.data).expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    held = set(json.loads(Path("~/data/agri_llava/heldout_categories.json").expanduser().read_text()))

    files = sorted(glob.glob("outputs/e1/zs_*.jsonl") + glob.glob("outputs/e2/teacher.jsonl")
                   + [f for f in glob.glob("outputs/e4/*.jsonl") + glob.glob("outputs/e4c/*.jsonl")
                      if not f.endswith(".long.jsonl")])
    runs = defaultdict(list)       # family -> list of (score array, closed mask)
    for f in files:
        run = Path(f).stem
        runs[re.sub(r"_s\d+$", "", run)].append(per_item(gt, f))

    rows = []
    ref = runs.get(a.reference)
    for fam, lst in runs.items():
        closed = [100 * s[c].mean() for s, c in lst]
        opn = [100 * s[~c].mean() for s, c in lst]
        p = ""
        if ref and fam != a.reference and len(lst) == len(ref):
            # pool seeds: compare per-item means across seeds
            p_open = paired_p(np.mean([s[~c] for s, c in lst], 0), np.mean([s[~c] for s, c in ref], 0))
            p_closed = paired_p(np.mean([s[c] for s, c in lst], 0), np.mean([s[c] for s, c in ref], 0))
            p = f"{p_closed:.3f} / {p_open:.3f}"
        fmt = lambda v: f"{np.mean(v):.1f}" + (f" ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else "")
        rows.append((name_of(fam), len(lst), fmt(closed), fmt(opn), p))
    rows.append(("Farm-LightSeek (reported)", "-", "85.9", "28.7", ""))
    rows.append(("Agri-LLaVA-7B (reported)", "-", "-", "30.8", ""))
    md = ["| Model | seeds | Closed acc | Open F1 | p vs SFT (closed / open) |", "|---|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    (out / "table_main.md").write_text("\n".join(md) + "\n")
    tex = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & Seeds & Closed Acc. & Open F1 & $p$ (closed/open) \\\\", "\\midrule"]
    tex += [f"{r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[4]} \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_main.tex").write_text("\n".join(tex).replace("±", "$\\pm$") + "\n")
    print("\n".join(md))

    # Per-category gain of each KD family over SFT vs training frequency (seed-averaged).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from agrivlm.data import build_train_pairs, category_counts
    freq = category_counts(p for p in build_train_pairs("~/data/agri_llava", ["vqa"]))
    cats = np.array([g["category"] for g in gt])
    if ref:
        ref_mean = np.mean([s for s, _ in ref], 0)
        for fam in [f for f in runs if f.endswith("_cb") and f != "sft_cb"]:
            gain = np.mean([s for s, _ in runs[fam]], 0) - ref_mean
            xs, ys = [], []
            for c in sorted(set(cats)):
                xs.append(freq.get(c, 0)); ys.append(100 * gain[cats == c].mean())
            plt.figure(figsize=(4.2, 3.2))
            plt.scatter(xs, ys, s=12, alpha=0.7)
            plt.axhline(0, color="gray", lw=0.8)
            plt.xlabel("training turns in category"); plt.ylabel(f"{name_of(fam)} − SFT (pts)")
            plt.tight_layout(); plt.savefig(out / f"fig_gain_vs_freq_{fam}.pdf"); plt.close()

    # Cascade + risk-coverage figures from E5.
    for f in sorted(glob.glob("outputs/e5/*.json")):
        r = json.loads(Path(f).read_text())
        rates = r["rates"]
        plt.figure(figsize=(4.2, 3.2))
        plt.plot(rates, r["random_curve"], "--", color="gray", label="random")
        plt.plot(rates, r["oracle_curve"], ":", color="black", label="oracle")
        for k, v in r["scores"].items():
            plt.plot(rates, v["curve"], label=k)
        plt.xlabel("escalation rate"); plt.ylabel("system quality"); plt.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(out / f"fig_cascade_{Path(f).stem}.pdf"); plt.close()
    held_rows = []
    for f in sorted(glob.glob("outputs/e5/*.json")):
        r = json.loads(Path(f).read_text())
        for k, v in r["scores"].items():
            c = v["calibrated"]["0.2"]
            held_rows.append(f"| {Path(f).stem} | {k} | {v['aurc']:.4f} | {v.get('error_auroc') or float('nan'):.3f} | "
                             f"{v.get('unseen_auroc', float('nan')):.3f} | {100 * c['system_quality']:.1f} | "
                             f"{100 * c['random_at_same_rate']:.1f} |")
    if held_rows:
        (out / "table_escalation.md").write_text(
            "| run | score | AURC↓ | error AUROC↑ | unseen AUROC↑ | quality @20% | random @20% |\n|---|---|---|---|---|---|---|\n"
            + "\n".join(held_rows) + "\n")
    e6 = [json.loads(Path(f).read_text()) for f in sorted(glob.glob("outputs/e6/*.json"))]
    if e6:
        lines = ["| model | device | quant | params (M) | p50 latency (s) | p95 (s) | tok/s | peak mem (GiB) |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {Path(x['model']).name} | {x['gpu'] or 'cpu x' + str(x['threads'])} | {x['quant']} | {x['params_m']:.0f} | "
                  f"{x['latency_p50_s']:.3f} | {x['latency_p95_s']:.3f} | {x['tokens_per_s']:.1f} | {x['peak_mem_gib']:.2f} |" for x in e6]
        (out / "table_deploy.md").write_text("\n".join(lines) + "\n")
    print(f"assets in {out}/: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()
