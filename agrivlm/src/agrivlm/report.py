"""Collect every finished result into one Markdown file for the thesis.

Reads ``outputs/preds/*.scores.json`` (accuracy), ``outputs/deploy/*.json`` (speed and
memory) and ``outputs/escalation*/escalation.json`` (cascade), and writes
``outputs/RESULTS.md``. Safe to run at any point: missing pieces are just absent.

    python scripts/collect_results.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_PAPER = {"closed": 85.9, "open_f1": 28.7, "agri_llava_closed": 89.3, "agri_llava_open_f1": 30.8}


def _load(path: Path):
    with open(path) as f:
        return json.load(f)


def accuracy_table(root: Path) -> list[str]:
    lines = ["| Run | Split | n | Closed acc (official) | Open F1 (official) | Closed acc (strict) | Mean latency (s) |",
             "|---|---|---|---|---|---|---|",
             f"| Farm-LightSeek ~1B (paper) | test | | {BASE_PAPER['closed']} | {BASE_PAPER['open_f1']} | | |",
             f"| Agri-LLaVA 7B (paper) | test | | {BASE_PAPER['agri_llava_closed']} | {BASE_PAPER['agri_llava_open_f1']} | | |"]
    for p in sorted(root.glob("preds/*.scores.json")):
        r = _load(p)
        name = p.name.removesuffix(".scores.json")
        split = "calib" if "calib" in name else "test"
        o, s = r["official"], r["strict"]
        lines.append(f"| {name} | {split} | {r['n']} | {o['closed_accuracy']:.1f} | {o['open_f1']:.1f} "
                     f"| {s['closed_accuracy']:.1f} | {r['mean_latency_s']:.2f} |")
    return lines


def deploy_table(root: Path) -> list[str]:
    files = sorted(root.glob("deploy/*.json"))
    if not files:
        return []
    lines = ["| Model | Precision | Device | Params (M) | Weights (GB) | Peak mem (GB) | p50 latency (s) | tokens/s |",
             "|---|---|---|---|---|---|---|---|"]
    for p in files:
        r = _load(p)
        mem = r.get("gpu_peak_allocated_gb", r.get("mps_driver_allocated_gb", r.get("process_peak_rss_gb", 0)))
        lines.append(f"| {p.stem} | {r['precision']} | {r['device']} | {r['parameters_millions']:.0f} "
                     f"| {r['weights_gb']:.2f} | {mem:.2f} | {r['p50_latency_s']:.2f} | {r['tokens_per_s']:.1f} |")
    return lines


def escalation_table(root: Path) -> list[str]:
    files = sorted(root.glob("escalation*/escalation.json"))
    if not files:
        return []
    lines = ["| Run | Student | Teacher | AURC (oracle) | Beats random at every rate | Unseen AUROC | Quality at 20% escalated |",
             "|---|---|---|---|---|---|---|"]
    for p in files:
        r = _load(p)
        at20 = next((b["system_quality"] for b in r.get("calibrated_budgets", []) if abs(b["target_rate"] - 0.2) < 1e-9), None)
        lines.append(f"| {p.parent.name} | {r['student_quality']:.3f} | {r['teacher_quality']:.3f} "
                     f"| {r['aurc']:.3f} ({r['oracle_aurc']:.3f}) | {r['beats_random_at_every_rate']} "
                     f"| {r.get('unseen_auroc', float('nan')):.3f} | {'' if at20 is None else f'{at20:.3f}'} |")
    return lines


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--out", default="outputs/RESULTS.md")
    args = ap.parse_args(argv)
    root = Path(args.root)
    parts = ["# Results", "", "## Accuracy on Agri-LLaVA VQA-Bench", "", *accuracy_table(root)]
    if (d := deploy_table(root)):
        parts += ["", "## Deployment cost", "", *d]
    if (e := escalation_table(root)):
        parts += ["", "## Edge -> cloud escalation", "", *e]
    text = "\n".join(parts) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)
    return text


if __name__ == "__main__":
    main()
