"""E4 — distil the teacher into the ~1B student (offline KD from the top-k cache).

Loss per batch:  lambda_ce * CE(ground truth)  +  lambda_kd * D(student || cached teacher)
with D one of fkl / rkl / skl / srkl (``kind="ce"`` trains on labels only — the
baseline every KD variant is compared against). Rare-class weighting multiplies both
terms by a per-sample weight from the class-balanced formula (Cui et al., 2019).

    python scripts/train_student.py --config configs/student_kd.yaml --kind rkl
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from agrivlm.data import read_jsonl
from agrivlm.distill import (
    DIVERGENCES, TopKCache, class_balanced_weights, per_sample_weights,
    sequence_cross_entropy, topk_distillation_loss,
)
from agrivlm.train.loop import TrainConfig, train_loop
from agrivlm.utils import parse_args, save_args, str2bool

KINDS = ("ce",) + DIVERGENCES


def stack_teacher(rows, encoded, cache: TopKCache, la: int, device) -> tuple:
    """Teacher top-k for a batch, padded to the student's answer length ``la``.

    Returns (ids (B, la, k), logprobs (B, la, k), ok (B,)). ``ok`` is False for an
    example whose cached answer tokens differ from the student's tokenization; its KD
    term is then dropped (CE still applies) rather than silently misaligned.
    """
    k = cache.k
    ids = torch.zeros(len(rows), la, k, dtype=torch.long)
    lps = torch.full((len(rows), la, k), math.log(1.0 / (k + 1)))  # finite padding, masked out
    ok = torch.zeros(len(rows), dtype=torch.bool)
    for i, (row, enc) in enumerate(zip(rows, encoded)):
        if row["id"] not in cache:
            continue
        rec = cache.get(row["id"])
        if rec["answer_ids"].tolist() != list(enc["answer_ids"]):
            continue
        n = min(la, rec["topk_ids"].shape[0])
        ids[i, :n] = rec["topk_ids"][:n].long()
        lps[i, :n] = rec["topk_logprobs"][:n].float()
        ok[i] = True
    return ids.to(device), lps.to(device), ok.to(device)


def make_step(student, kind: str, cache: TopKCache | None, alpha: float, lambda_ce: float,
              lambda_kd: float, class_weights: dict | None):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if kind != "ce" and cache is None:
        raise ValueError("KD needs a teacher cache (--cache-dir)")

    def step(rows):
        encoded = [student.encode(r) for r in rows]
        batch = student.collate(encoded)
        logits, labels, mask = student.answer_logits(batch)
        weights = None
        if class_weights:
            weights = per_sample_weights([r.get("category") for r in rows], class_weights,
                                         default=1.0).to(logits.device)
        ce = sequence_cross_entropy(logits, labels, sample_weights=weights)
        loss = lambda_ce * ce
        metrics = {"ce": float(ce.detach())}
        if kind != "ce":
            ids, lps, ok = stack_teacher(rows, encoded, cache, logits.shape[1], logits.device)
            kd_mask = mask & ok[:, None]
            if kd_mask.any():
                kd = topk_distillation_loss(logits, ids, lps, kd_mask, kind, alpha,
                                            sample_weights=weights)
                loss = loss + lambda_kd * kd
                metrics["kd"] = float(kd.detach())
            metrics["kd_coverage"] = float(ok.float().mean())
        return loss, metrics

    return step


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", default="OpenGVLab/InternVL2_5-1B")
    p.add_argument("--train-file", default="data/processed/train.jsonl")
    p.add_argument("--class-counts", default="data/processed/class_counts.json")
    p.add_argument("--cache-dir", default="outputs/teacher_cache")
    p.add_argument("--kind", default="rkl", choices=KINDS)
    p.add_argument("--alpha", type=float, default=0.1, help="skew for skl/srkl")
    p.add_argument("--lambda-ce", type=float, default=1.0)
    p.add_argument("--lambda-kd", type=float, default=1.0)
    p.add_argument("--rare-beta", type=float, default=0.0,
                   help="class-balanced weighting beta (0 = off, e.g. 0.999)")
    p.add_argument("--out-dir", default=None, help="default: outputs/student_<kind>[_rare]")
    p.add_argument("--max-tiles", type=int, default=6)
    p.add_argument("--freeze-vision", type=str2bool, default=True)
    p.add_argument("--gradient-checkpointing", type=str2bool, default=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="use only the first N rows (smoke test)")
    p.add_argument("--resume-from", default=None, help="checkpoint dir to continue from")
    p.add_argument("--device", default=None)
    return p


def main(argv=None) -> dict:
    args = parse_args(build_parser(), argv)
    if args.out_dir is None:
        args.out_dir = f"outputs/student_{args.kind}" + ("_rare" if args.rare_beta else "")
    save_args(args, args.out_dir)
    torch.manual_seed(args.seed)

    from agrivlm.models import load_model
    student = load_model("student", args.resume_from or args.student, device=args.device,
                         train=True, max_tiles=args.max_tiles, freeze_vision=args.freeze_vision,
                         gradient_checkpointing=args.gradient_checkpointing)
    rows = read_jsonl(args.train_file)
    if args.limit:
        rows = rows[:args.limit]
    cache = TopKCache(args.cache_dir) if args.kind != "ce" else None
    if cache is not None:
        missing = sum(r["id"] not in cache for r in rows)
        print(f"teacher cache: {len(cache)} entries, k={cache.k}; {missing}/{len(rows)} rows not cached")
    weights = None
    if args.rare_beta:
        with open(args.class_counts) as f:
            weights = class_balanced_weights(json.load(f), beta=args.rare_beta)

    step = make_step(student, args.kind, cache, args.alpha, args.lambda_ce, args.lambda_kd, weights)
    cfg = TrainConfig(out_dir=args.out_dir, lr=args.lr, epochs=args.epochs, max_steps=args.max_steps,
                      batch_size=args.batch_size, grad_accum=args.grad_accum,
                      warmup_ratio=args.warmup_ratio, save_every=args.save_every,
                      log_every=args.log_every, seed=args.seed)
    summary = train_loop(student.trainable_parameters(), rows, step, student.save, cfg,
                         device=student.device, resume_from=args.resume_from)
    with open(Path(args.out_dir) / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
