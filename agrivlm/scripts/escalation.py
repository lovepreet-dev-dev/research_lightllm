"""E5: does the student's confidence know when to escalate to the cloud teacher? (CPU only)

  python scripts/escalation.py --student outputs/e4/ours_s0.jsonl --teacher outputs/e2/teacher.jsonl \
      --heldout ~/data/agri_llava/heldout_categories.json --out outputs/e5/ours_s0.json

Per item quality uses the official VQA-Bench scorer (closed: hit, open: token F1). Confidence
scores come only from what the edge model produced while answering (no extra pass):
  mean_prob, min_prob  — from generated-token log-probs
  entropy              — 1 - mean token entropy / log V
  type_aware           — closed: yes/no margin; open: mean_prob   (our default)
Threshold calibration: test images are split 50/50 (seed) into calibration / evaluation halves;
the threshold for a target escalation rate is fitted on the first and applied to the second.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import load_predictions, score_official
from agrivlm.eval.selective import (aurc, auroc, cascade_curve, oracle_aurc, oracle_cascade_curve,
                                    random_cascade_curve)
from agrivlm.routing import (batch_sequence_confidence, calibrate_threshold, route, yes_no_confidence)

VOCAB = 151_665
RATES = [round(r, 2) for r in np.arange(0.0, 1.0001, 0.05)]


def confidences(pred: list[dict], types: list[str]) -> dict[str, np.ndarray]:
    lps = [p["token_logprobs"] for p in pred]
    mean_p = batch_sequence_confidence(lps, "mean_prob")
    min_p = batch_sequence_confidence(lps, "min_prob")
    ent = np.array([1 - np.mean(p["token_entropies"]) / np.log(VOCAB) for p in pred])
    yn = yes_no_confidence(np.array([p["logp_yes"] for p in pred]), np.array([p["logp_no"] for p in pred]))
    closed = np.array([t == "CLOSED" for t in types])
    return {"mean_prob": mean_p, "min_prob": min_p, "entropy": ent,
            "type_aware": np.where(closed, yn, mean_p)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", default="~/data/agri_llava/vqa")
    ap.add_argument("--heldout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.data).expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    sp, tp = load_predictions(a.student), load_predictions(a.teacher)
    gt = gt[: len(sp)]
    sq = np.array([i["score"] for i in score_official(gt, sp)[1]])
    tq = np.array([i["score"] for i in score_official(gt, tp[: len(sp)])[1]])
    types = [g["answer_type"] for g in gt]
    conf = confidences(sp, types)

    rng = np.random.default_rng(a.seed)
    images = sorted({g["image"] for g in gt})
    calib_imgs = set(rng.choice(images, len(images) // 2, replace=False).tolist())
    calib = np.array([g["image"] in calib_imgs for g in gt])
    ev = ~calib

    res = {"n": len(gt), "student_quality": sq.mean(), "teacher_quality": tq.mean(),
           "oracle_aurc": oracle_aurc(sq), "rates": RATES,
           "random_curve": random_cascade_curve(sq[ev], tq[ev], RATES).tolist(),
           "oracle_curve": oracle_cascade_curve(sq[ev], tq[ev], RATES).tolist(), "scores": {}}
    held = set(json.loads(Path(a.heldout).expanduser().read_text())) if a.heldout else None
    for name, c in conf.items():
        r = {"aurc": aurc(c, sq), "curve": cascade_curve(c[ev], sq[ev], tq[ev], RATES).tolist(), "calibrated": {}}
        for target in (0.1, 0.2, 0.3):
            thr = calibrate_threshold(c[calib], target)
            esc = route(c[ev], thr)
            sys_q = np.where(esc, tq[ev], sq[ev]).mean()
            r["calibrated"][str(target)] = {"realised_rate": float(esc.mean()), "system_quality": float(sys_q),
                                            "random_at_same_rate": float((1 - esc.mean()) * sq[ev].mean() + esc.mean() * tq[ev].mean())}
        if held:
            lab = np.array([g["category"] in held for g in gt])
            if 0 < lab.sum() < lab.size:
                r["unseen_auroc"] = auroc(1 - c, lab)
        r["error_auroc"] = auroc(1 - c, sq < 0.5) if 0 < (sq < 0.5).sum() < sq.size else None
        res["scores"][name] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(f"student {sq.mean():.4f}  teacher {tq.mean():.4f}  oracle AURC {res['oracle_aurc']:.4f}")
    for name, r in res["scores"].items():
        cal = r["calibrated"]["0.2"]
        print(f"{name:<11} AURC {r['aurc']:.4f}  err-AUROC {r['error_auroc'] or float('nan'):.3f}  "
              f"unseen-AUROC {r.get('unseen_auroc', float('nan')):.3f}  "
              f"@20%: {cal['system_quality']:.4f} vs random {cal['random_at_same_rate']:.4f} (rate {cal['realised_rate']:.2f})")


if __name__ == "__main__":
    main()
