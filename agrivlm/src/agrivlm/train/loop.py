"""A small, model-agnostic training loop (used for teacher LoRA and student KD).

The model-specific part is a ``step_fn(rows) -> (loss, metrics)``; everything else —
shuffling, gradient accumulation, AdamW, warmup + cosine schedule, bf16 autocast,
gradient clipping, logging, checkpoints and resume — lives here once.

Resume: every checkpoint directory holds the model (written by ``save_fn``) and
``trainer_state.pt``. Re-running with ``resume_from=<that dir>`` (and the model loaded
from the same dir) continues from the same optimizer step, replaying the same
data order, so a job killed by the HPC walltime loses at most ``save_every`` steps.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch


@dataclass
class TrainConfig:
    out_dir: str = "outputs/run"
    lr: float = 2e-5
    weight_decay: float = 0.0
    epochs: float = 1.0
    max_steps: int | None = None        # optimizer steps; overrides epochs when set
    batch_size: int = 4
    grad_accum: int = 4
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    log_every: int = 10
    save_every: int = 500               # optimizer steps; 0 = only the final save
    seed: int = 0
    precision: str = "bf16"             # autocast dtype on CUDA: bf16 | fp16 | fp32
    skip_bad_batches: bool = True       # unreadable image / CUDA OOM -> skip, count, continue
    max_bad_batches: int = 50


def lr_lambda(warmup: int, total: int) -> Callable[[int], float]:
    def f(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return f


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(seed * 100_003 + epoch).shuffle(order)
    return order


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision in {"bf16", "fp16"}:
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
    return torch.autocast(device.type, enabled=False)


def train_loop(params: Sequence[torch.nn.Parameter], rows: Sequence[dict],
               step_fn: Callable[[list[dict]], tuple[torch.Tensor, dict]],
               save_fn: Callable[[str], None], cfg: TrainConfig,
               device: torch.device | str = "cpu", resume_from: str | None = None) -> dict:
    device = torch.device(device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train_config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=1)

    params = [p for p in params if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    micro_per_epoch = math.ceil(len(rows) / cfg.batch_size)
    total = cfg.max_steps or max(1, math.ceil(micro_per_epoch * cfg.epochs / cfg.grad_accum))
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(int(cfg.warmup_ratio * total), total))

    step, micro_done, bad = 0, 0, 0
    if resume_from:
        state = torch.load(Path(resume_from) / "trainer_state.pt", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, micro_done, bad = state["step"], state["micro_done"], state.get("bad", 0)
        print(f"resumed at optimizer step {step} ({micro_done} micro-batches done)")

    def checkpoint(name: str) -> None:
        path = out / name
        path.mkdir(parents=True, exist_ok=True)
        save_fn(str(path))
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "step": step, "micro_done": micro_done, "bad": bad},
                   path / "trainer_state.pt")

    log = open(out / "train_log.jsonl", "a")
    running: dict[str, float] = {}
    n_running, t0 = 0, time.time()
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    finished = step >= total
    epoch = 0
    while not finished:
        order = epoch_order(len(rows), cfg.seed, epoch)
        for start in range(0, len(order), cfg.batch_size):
            if micro < micro_done:          # replay: skip what the resumed run already did
                micro += 1
                continue
            batch = [rows[i] for i in order[start:start + cfg.batch_size]]
            try:
                with _autocast(device, cfg.precision):
                    loss, metrics = step_fn(batch)
                (loss / cfg.grad_accum).backward()
            except (OSError, ValueError, torch.cuda.OutOfMemoryError) as err:
                if not cfg.skip_bad_batches:
                    raise
                bad += 1
                print(f"skipping batch at micro-step {micro}: {type(err).__name__}: {err}")
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if bad > cfg.max_bad_batches:
                    raise RuntimeError(f"more than {cfg.max_bad_batches} bad batches") from err
                micro += 1
                micro_done = micro
                continue
            metrics = {"loss": float(loss.detach()), **{k: float(v) for k, v in metrics.items()}}
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v
            n_running += 1
            micro += 1
            micro_done = micro
            if micro % cfg.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.log_every == 0 or step == total:
                rec = {"step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0],
                       "grad_norm": float(grad_norm), "bad_batches": bad,
                       "sec_per_step": (time.time() - t0) / cfg.log_every,
                       **{k: v / max(1, n_running) for k, v in running.items()}}
                print(json.dumps(rec))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                running, n_running, t0 = {}, 0, time.time()
            if cfg.save_every and step % cfg.save_every == 0 and step < total:
                checkpoint(f"checkpoint-{step}")
            if step >= total:
                finished = True
                break
        epoch += 1
    log.close()
    checkpoint("final")
    return {"steps": step, "micro_batches": micro_done, "bad_batches": bad,
            "final_dir": str(out / "final")}
