"""E1 / E4 / E6 — generate answers for a split and score them.

Each output line keeps what the escalation analysis needs (E5):
``{question_id, id, answer, n_tokens, token_logprobs, logit_yes, logit_no,
conf_mean, conf_min, conf_yesno, conf, latency_s}`` where ``conf`` is the yes/no
confidence when the answer starts with yes/no, else the geometric-mean token
probability. Runs are resumable: finished ids are skipped on restart. When done the
file is rewritten in split order (the scorer requires it) and ``scores.json`` is written.

    python scripts/predict.py --model student --path OpenGVLab/InternVL2_5-1B \\
        --split data/processed/test.jsonl --answers data/processed/test_answers.json \\
        --out outputs/preds/student_base_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agrivlm.data import read_jsonl
from agrivlm.routing.confidence import sequence_confidence, yes_no_confidence
from agrivlm.utils import parse_args, save_args


def confidence_fields(rec: dict) -> dict:
    lps = rec.get("token_logprobs") or []
    mean = sequence_confidence(lps, "mean_prob") if lps else 0.0
    low = sequence_confidence(lps, "min_prob") if lps else 0.0
    yn = None
    if rec.get("first_is_yes_no") and rec.get("logit_yes") is not None:
        yn = float(yes_no_confidence(rec["logit_yes"], rec["logit_no"]))
    return {"conf_mean": mean, "conf_min": low, "conf_yesno": yn,
            "conf": yn if yn is not None else mean}


def run_predictions(model, rows: list[dict], out_path: str | Path, max_new_tokens: int = 128,
                    log_every: int = 50) -> list[dict]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} already predicted, {len(todo)} to go")
    with open(out_path, "a", encoding="utf-8") as f:
        for n, row in enumerate(todo):
            t0 = time.perf_counter()
            try:
                rec = model.generate(row, max_new_tokens=max_new_tokens)
            except OSError as err:  # unreadable image: record an empty answer, keep going
                rec = {"answer": "", "n_tokens": 0, "token_logprobs": [], "error": repr(err)}
            rec["latency_s"] = time.perf_counter() - t0
            rec.update(confidence_fields(rec))
            rec = {"id": row["id"], "question_id": row.get("question_id"), **rec}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[row["id"]] = rec
            if n % log_every == 0:
                print(f"{n}/{len(todo)}  {rec['latency_s']:.2f}s  {rec['answer'][:60]!r}", flush=True)
    ordered = [done[r["id"]] for r in rows]
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return ordered


def score_file(answers_path: str | Path, preds: list[dict], out_path: str | Path) -> dict:
    from agrivlm.eval.agri_vqa import load_answers, score_official, score_strict
    gt = load_answers(answers_path)
    by_qid = {p["question_id"]: p for p in preds}
    gt = [g for g in gt if g["question_id"] in by_qid]          # partial runs (--limit)
    aligned = [by_qid[g["question_id"]] for g in gt]
    official, _ = score_official(gt, aligned)
    strict, _ = score_strict(gt, aligned)
    lat = sorted(p["latency_s"] for p in preds)
    result = {"official": official, "strict": strict, "n": len(aligned),
              "mean_latency_s": sum(lat) / len(lat), "p50_latency_s": lat[len(lat) // 2]}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=["student", "teacher"])
    p.add_argument("--path", default=None, help="model id or checkpoint dir (default: the base model)")
    p.add_argument("--lora", default=None, help="teacher only: LoRA adapter dir")
    p.add_argument("--split", default="data/processed/test.jsonl")
    p.add_argument("--answers", default=None, help="official answers JSON; scores when given")
    p.add_argument("--out", required=True, help="predictions JSONL")
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32", "int8", "int4"])
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-tiles", type=int, default=6, help="student only")
    p.add_argument("--max-pixels", type=int, default=512 * 28 * 28, help="teacher only")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    return p


def main(argv=None) -> dict | None:
    args = parse_args(build_parser(), argv)
    out = Path(args.out)
    save_args(args, out.parent, out.stem + ".args.json")
    from agrivlm.models import load_model
    if args.model == "student":
        model = load_model("student", args.path, device=args.device, precision=args.precision,
                           max_tiles=args.max_tiles)
    else:
        model = load_model("teacher", args.path, lora_path=args.lora, device=args.device,
                           precision=args.precision, max_pixels=args.max_pixels)
    rows = read_jsonl(args.split)
    if args.limit:
        rows = rows[:args.limit]
    preds = run_predictions(model, rows, out, args.max_new_tokens)
    if args.answers:
        result = score_file(args.answers, preds, out.with_suffix(".scores.json"))
        o = result["official"]
        print(f"closed acc {o['closed_accuracy']:.2f} | open F1 {o['open_f1']:.2f} "
              f"| n={result['n']} | strict closed {result['strict']['closed_accuracy']:.2f}")
        return result
    return None


if __name__ == "__main__":
    main()
