"""Pieces shared by training (SFT / KD) and the teacher log-prob cache.

Only answer positions ever go through the LM head: with image tokens a sequence is 1-2k tokens
long and full-vocabulary logits for a batch would need several GB.
"""
from __future__ import annotations

import math

import torch

from agrivlm.vlm import IGNORE_INDEX


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The ``*ForConditionalGeneration`` module under an optional PEFT wrapper."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def answer_logits(model: torch.nn.Module, enc: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits predicting each answer token.

    Returns ``logits`` (N, V), ``targets`` (N,) and ``row`` (N,) — the batch row of each token —
    in row-major order (row 0's answer tokens first, in sequence order).
    """
    core = unwrap(model)
    inputs = {k: v for k, v in enc.items() if k != "labels"}
    hidden = core.model(**inputs, use_cache=False).last_hidden_state  # B, T, H
    labels = enc["labels"]
    sel = labels[:, 1:].ne(IGNORE_INDEX)
    h = hidden[:, :-1][sel]
    targets = labels[:, 1:][sel]
    row = torch.arange(labels.shape[0], device=labels.device)[:, None].expand_as(sel)[sel]
    return core.lm_head(h), targets, row


def per_row_mean(values: torch.Tensor, row: torch.Tensor, n_rows: int) -> torch.Tensor:
    tot = torch.zeros(n_rows, device=values.device, dtype=torch.float32).index_add_(0, row, values.float())
    cnt = torch.zeros(n_rows, device=values.device, dtype=torch.float32).index_add_(
        0, row, torch.ones_like(values, dtype=torch.float32))
    return tot / cnt.clamp_min(1.0)


def dense_from_topk(ids: torch.Tensor, logp: torch.Tensor, vocab: int) -> torch.Tensor:
    """Full log-distribution from a top-k cache: the k cached tokens keep their log-probs and the
    remaining mass is spread uniformly over the other ``vocab - k`` tokens."""
    k = ids.shape[-1]
    logp = logp.float()
    rest = (1.0 - logp.exp().sum(-1, keepdim=True)).clamp_min(1e-8)
    dense = (rest.log() - math.log(vocab - k)).expand(*ids.shape[:-1], vocab).clone()
    return dense.scatter_(-1, ids.long(), logp)


def freeze_vision(model: torch.nn.Module) -> int:
    """Freeze the vision encoder (``vision_tower`` / ``visual``); returns #frozen params."""
    n = 0
    for name, p in unwrap(model).named_parameters():
        if ".vision_tower." in f".{name}" or ".visual." in f".{name}":
            p.requires_grad_(False)
            n += p.numel()
    return n
