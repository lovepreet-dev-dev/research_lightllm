"""E5 — confidence-aware edge -> cloud escalation, evaluated from saved predictions.

Inputs are prediction files written by ``scripts/predict.py``: the student and the
teacher on the test split, plus the student on the calibration split (used only to fix
the threshold, never the test split). Questions:

1. Does the student's confidence rank its own errors? (AURC vs oracle)
2. Does confidence-based escalation beat random escalation at every rate? (cascade curves)
3. At a fixed budget (e.g. 20% of queries to the cloud), what quality and latency does
   the combined system reach? (threshold chosen on calibration, applied to test)
4. Does low confidence flag unseen diseases? (AUROC, unseen = category absent from training)

Runs on the laptop: NumPy only (matplotlib optional for the figure).

    python scripts/analyze_escalation.py --config configs/escalation.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from agrivlm.data import read_jsonl
from agrivlm.eval.agri_vqa import load_answers, score_official
from agrivlm.eval.selective import (
    aurc, auroc, cascade_curve, oracle_aurc, oracle_cascade_curve, random_cascade_curve,
)
from agrivlm.routing.policy import CostModel, calibrate_threshold, cascade_scores, route
from agrivlm.utils import parse_args

RATES = [round(r, 2) for r in np.linspace(0.0, 1.0, 21)]


def _by_qid(preds: list[dict]) -> dict:
    return {p["question_id"]: p for p in preds}


def item_quality(answers: list[dict], preds: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Per-item quality in [0, 1] (closed: hit, open: F1) aligned to ``answers``."""
    by = _by_qid(preds)
    gt = [g for g in answers if g["question_id"] in by]
    _, items = score_official(gt, [by[g["question_id"]] for g in gt])
    return np.array([i["score"] for i in items]), gt


def analyze(answers: list[dict], student: list[dict], teacher: list[dict],
            test_rows: list[dict] | None = None, calib_answers: list[dict] | None = None,
            calib_student: list[dict] | None = None, conf_key: str = "conf",
            target_rates=(0.1, 0.2, 0.3), cost: CostModel | None = None) -> dict:
    s_by, t_by = _by_qid(student), _by_qid(teacher)
    answers = [g for g in answers if g["question_id"] in s_by and g["question_id"] in t_by]
    s_q, _ = item_quality(answers, student)
    t_q, _ = item_quality(answers, teacher)
    conf = np.array([float(s_by[g["question_id"]][conf_key]) for g in answers])
    types = np.array([g["answer_type"] for g in answers])

    result: dict = {
        "n": len(answers), "conf_key": conf_key,
        "student_quality": float(s_q.mean()), "teacher_quality": float(t_q.mean()),
        "aurc": aurc(conf, s_q), "oracle_aurc": oracle_aurc(s_q),
        "by_type": {},
    }
    for kind in ("OPEN", "CLOSED"):
        m = types == kind
        if m.any():
            result["by_type"][kind] = {
                "n": int(m.sum()), "student": float(s_q[m].mean()), "teacher": float(t_q[m].mean()),
                "aurc": aurc(conf[m], s_q[m]), "oracle_aurc": oracle_aurc(s_q[m])}

    ours = cascade_curve(conf, s_q, t_q, RATES)
    rand = random_cascade_curve(s_q, t_q, RATES)
    orac = oracle_cascade_curve(s_q, t_q, RATES)
    result["curves"] = {"rates": RATES, "confidence": ours.tolist(), "random": rand.tolist(),
                        "oracle": orac.tolist()}
    inner = slice(1, len(RATES) - 1)
    result["beats_random_at_every_rate"] = bool(np.all(ours[inner] > rand[inner]))
    result["mean_gain_over_random"] = float((ours[inner] - rand[inner]).mean())

    if test_rows is not None:
        unseen_by = {r["question_id"]: bool(r.get("unseen")) for r in test_rows}
        labels = np.array([unseen_by.get(g["question_id"], False) for g in answers])
        result["n_unseen"] = int(labels.sum())
        if 0 < labels.sum() < labels.size:
            result["unseen_auroc"] = auroc(1.0 - conf, labels)
            result["unseen_student_quality"] = float(s_q[labels].mean())
            result["seen_student_quality"] = float(s_q[~labels].mean())

    if calib_student is not None:
        cal_by = _by_qid(calib_student)
        cal_conf = np.array([float(cal_by[g["question_id"]][conf_key])
                             for g in (calib_answers or calib_student)
                             if g["question_id"] in cal_by])
        budgets = []
        for rate in target_rates:
            thr = calibrate_threshold(cal_conf, rate)
            esc = route(conf, thr)
            entry = {"target_rate": rate, "threshold": thr, "realised_rate": float(esc.mean()),
                     "system_quality": float(cascade_scores(s_q, t_q, esc).mean())}
            if cost is not None:
                entry["cost"] = cost.summarise(esc)
            budgets.append(entry)
        result["calibrated_budgets"] = budgets
    return result


def write_outputs(result: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "escalation.json", "w") as f:
        json.dump(result, f, indent=1)
    c = result["curves"]
    with open(out / "cascade_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escalation_rate", "confidence", "random", "oracle"])
        for row in zip(c["rates"], c["confidence"], c["random"], c["oracle"]):
            w.writerow(row)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(c["rates"], c["oracle"], color="0.6", linestyle="--", label="oracle (upper bound)")
    ax.plot(c["rates"], c["confidence"], color="tab:blue", linewidth=2, label="escalate by confidence")
    ax.plot(c["rates"], c["random"], color="0.3", linestyle=":", label="escalate at random")
    ax.set_xlabel("share of questions sent to the cloud teacher")
    ax.set_ylabel("system quality (closed hit / open F1)")
    ax.set_title("Edge-first cascade on VQA-Bench test")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "cascade_curves.png", dpi=200)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", default="data/processed/test_answers.json")
    p.add_argument("--test-split", default="data/processed/test.jsonl", help="for unseen flags")
    p.add_argument("--student", required=True, help="student predictions on test")
    p.add_argument("--teacher", required=True, help="teacher predictions on test")
    p.add_argument("--calib-answers", default="data/processed/calib_answers.json")
    p.add_argument("--calib-student", default=None, help="student predictions on calib")
    p.add_argument("--conf-key", default="conf", choices=["conf", "conf_mean", "conf_min"])
    p.add_argument("--target-rates", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--edge-latency", type=float, default=None, help="s/query; from benchmark.json")
    p.add_argument("--cloud-latency", type=float, default=None, help="s/query; from benchmark.json")
    p.add_argument("--network-rtt", type=float, default=0.3)
    p.add_argument("--uplink-bytes", type=int, default=200_000)
    p.add_argument("--out-dir", required=True)
    return p


def main(argv=None) -> dict:
    args = parse_args(build_parser(), argv)
    cost = None
    if args.edge_latency is not None and args.cloud_latency is not None:
        cost = CostModel(args.edge_latency, args.cloud_latency, args.network_rtt, args.uplink_bytes)
    result = analyze(
        load_answers(args.answers), read_jsonl(args.student), read_jsonl(args.teacher),
        test_rows=read_jsonl(args.test_split) if args.test_split else None,
        calib_answers=load_answers(args.calib_answers) if args.calib_student else None,
        calib_student=read_jsonl(args.calib_student) if args.calib_student else None,
        conf_key=args.conf_key, target_rates=args.target_rates, cost=cost)
    write_outputs(result, args.out_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=1))
    return result


if __name__ == "__main__":
    main()
