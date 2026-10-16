"""E3 — run the (LoRA-adapted) teacher over the training answers once and store its
top-k next-token log-probabilities for every answer token.

Logits are cut to the vocabulary both models share (ids < 151,665 — Qwen's text and
special tokens; InternVL's extra image tokens start at 151,665 and the teacher's
embedding padding rows are never real tokens), then log-softmaxed and top-k'd.

    python scripts/cache_teacher.py --config configs/cache_teacher.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from agrivlm.data import read_jsonl
from agrivlm.distill.cache import TopKCacheWriter
from agrivlm.utils import parse_args, save_args

SHARED_VOCAB = 151_665


def topk_from_logits(logits: torch.Tensor, mask: torch.Tensor, k: int, shared_vocab: int):
    """(B, La, V) logits -> per-example (L_i, k) top-k ids and log-probs (valid rows only)."""
    log_probs = F.log_softmax(logits[..., :shared_vocab].float(), dim=-1)
    values, ids = log_probs.topk(k, dim=-1)
    out = []
    for i in range(logits.shape[0]):
        n = int(mask[i].sum())
        out.append((ids[i, :n], values[i, :n]))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--lora", default="outputs/teacher_lora/final",
                   help="LoRA adapter dir; empty string for the base teacher")
    p.add_argument("--train-file", default="data/processed/train.jsonl")
    p.add_argument("--out-dir", default="outputs/teacher_cache")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--shared-vocab", type=int, default=SHARED_VOCAB)
    p.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    return p


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(build_parser(), argv)
    save_args(args, args.out_dir, "cache_args.json")
    from agrivlm.models import load_model
    teacher = load_model("teacher", args.teacher, lora_path=args.lora or None,
                         device=args.device, max_pixels=args.max_pixels)
    rows = read_jsonl(args.train_file)
    if args.limit:
        rows = rows[:args.limit]
    stats = {"cached": 0, "failed": 0, "answer_tokens": 0, "teacher_nll_sum": 0.0,
             "top1_matches_label": 0, "topk_mass_sum": 0.0}
    failed_log = open(Path(args.out_dir) / "failed.jsonl", "w")
    with TopKCacheWriter(args.out_dir, args.k, args.shared_vocab, teacher=args.teacher,
                         shard_size=args.shard_size) as writer:
        for n, row in enumerate(rows):
            try:
                enc = teacher.encode(row)
                logits, labels, mask = teacher.answer_logits(teacher.collate([enc]))
            except (OSError, ValueError, torch.cuda.OutOfMemoryError) as err:
                stats["failed"] += 1
                failed_log.write(json.dumps({"id": row["id"], "error": repr(err)}) + "\n")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            ids, lps = topk_from_logits(logits, mask, args.k, args.shared_vocab)[0]
            gold = labels[0, :ids.shape[0]]
            writer.add(row["id"], enc["answer_ids"], ids, lps)
            lp_all = F.log_softmax(logits[0, :ids.shape[0], :args.shared_vocab].float(), -1)
            stats["teacher_nll_sum"] -= float(lp_all.gather(-1, gold[:, None]).sum())
            stats["top1_matches_label"] += int((ids[:, 0] == gold).sum())
            stats["topk_mass_sum"] += float(lps.exp().sum(-1).sum())
            stats["answer_tokens"] += int(ids.shape[0])
            stats["cached"] += 1
            if n % 500 == 0:
                print(f"{n}/{len(rows)} cached={stats['cached']} failed={stats['failed']}", flush=True)
    failed_log.close()
    t = max(1, stats["answer_tokens"])
    summary = {"cached": stats["cached"], "failed": stats["failed"], "answer_tokens": t,
               "teacher_nll_per_token": stats["teacher_nll_sum"] / t,
               "teacher_top1_accuracy": stats["top1_matches_label"] / t,
               "mean_topk_mass": stats["topk_mass_sum"] / t}
    with open(Path(args.out_dir) / "cache_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
