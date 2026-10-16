"""E2 — adapt the 7B teacher to agriculture with LoRA (cross-entropy on answer tokens).

A better teacher sets the ceiling for the student, and the escalation step sends hard
questions to it, so it should first match or beat the base paper's Agri-LLaVA-7B
(open-set F1 30.8). Only the LoRA adapter is saved (tens of MB).

    python scripts/train_teacher_lora.py --config configs/teacher_lora.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agrivlm.data import read_jsonl
from agrivlm.distill import sequence_cross_entropy
from agrivlm.train.loop import TrainConfig, train_loop
from agrivlm.utils import parse_args, save_args, str2bool


def make_step(teacher):
    def step(rows):
        batch = teacher.collate([teacher.encode(r) for r in rows])
        logits, labels, _ = teacher.answer_logits(batch)
        ce = sequence_cross_entropy(logits, labels)
        return ce, {"ce": float(ce.detach())}
    return step


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--train-file", default="data/processed/train.jsonl")
    p.add_argument("--out-dir", default="outputs/teacher_lora")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    p.add_argument("--gradient-checkpointing", type=str2bool, default=True)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume-from", default=None,
                   help="checkpoint dir with a saved adapter + trainer_state.pt")
    p.add_argument("--device", default=None)
    return p


def main(argv=None) -> dict:
    args = parse_args(build_parser(), argv)
    save_args(args, args.out_dir)
    torch.manual_seed(args.seed)

    from agrivlm.models import load_model
    teacher = load_model("teacher", args.teacher, device=args.device, max_pixels=args.max_pixels)
    if args.resume_from:
        from peft import PeftModel
        if args.gradient_checkpointing:
            teacher.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            teacher.model.enable_input_require_grads()
        teacher.model = PeftModel.from_pretrained(teacher.model, args.resume_from, is_trainable=True)
        teacher.model.train()
    else:
        teacher.add_lora(args.lora_r, args.lora_alpha, args.lora_dropout, args.gradient_checkpointing)
    rows = read_jsonl(args.train_file)
    if args.limit:
        rows = rows[:args.limit]
    cfg = TrainConfig(out_dir=args.out_dir, lr=args.lr, epochs=args.epochs, max_steps=args.max_steps,
                      batch_size=args.batch_size, grad_accum=args.grad_accum,
                      warmup_ratio=args.warmup_ratio, save_every=args.save_every,
                      log_every=args.log_every, seed=args.seed)
    summary = train_loop(teacher.trainable_parameters(), rows, make_step(teacher), teacher.save,
                         cfg, device=teacher.device, resume_from=args.resume_from)
    with open(Path(args.out_dir) / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
