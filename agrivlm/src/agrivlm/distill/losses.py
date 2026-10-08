"""Token-level distillation objectives for autoregressive (vision-)language models.

Notation: ``p`` is the teacher's next-token distribution, ``q`` the student's.

=========  ==============================  =========================================
kind       divergence                      reference
=========  ==============================  =========================================
``fkl``    KL(p || q)                      Hinton et al., 2014 — mode-covering
``rkl``    KL(q || p)                      MiniLLM, Gu et al., ICLR 2024 — mode-seeking
``skl``    KL(p || a*p + (1-a)*q)          DistiLLM, Ko et al., ICML 2024
``srkl``   KL(q || a*q + (1-a)*p)          DistiLLM, Ko et al., ICML 2024
=========  ==============================  =========================================

Why it matters here: forward KL pushes a small student to cover every mode of the
teacher, so when it lacks capacity it spreads probability between modes and writes
fluent text the teacher would not produce. Reverse KL concentrates the student on what
the teacher supports. Open-set answers (free-text symptom descriptions) are exactly
where the base paper's ~1B student falls behind its teacher.

Alignment convention: every function takes logits already aligned with their targets,
i.e. ``logits[:, t]`` predicts the token at ``labels[:, t]``. Use
:func:`shift_for_causal_lm` to get there from raw causal-LM outputs.

Vocabulary: teacher and student must share a tokenizer. Qwen2.5-VL-7B pads its
embedding table to 152,064 rows while Qwen2.5-0.5B / Qwen2.5-VL-3B use 151,936; the
extra rows are padding that the tokenizer never emits, so logits are sliced to the
shared prefix.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

DIVERGENCES = ("fkl", "rkl", "skl", "srkl")
IGNORE_INDEX = -100


def _shared_log_probs(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    if student_logits.shape[:-1] != teacher_logits.shape[:-1]:
        raise ValueError(
            f"student/teacher logits must share leading dims, got "
            f"{tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    v = min(student_logits.shape[-1], teacher_logits.shape[-1])
    s = student_logits[..., :v].float() / temperature
    t = teacher_logits[..., :v].detach().float() / temperature
    return F.log_softmax(s, dim=-1), F.log_softmax(t, dim=-1)


def _kl(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    """KL(a || b) summed over the vocabulary, from log-probabilities (0*log0 = 0)."""
    return F.kl_div(log_b, log_a, reduction="none", log_target=True).sum(-1)


def _log_mix(log_a: torch.Tensor, log_b: torch.Tensor, alpha: float) -> torch.Tensor:
    """log(alpha * a + (1 - alpha) * b), computed stably."""
    return torch.logsumexp(
        torch.stack([log_a + math.log(alpha), log_b + math.log1p(-alpha)]), dim=0)


def token_divergence(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                     kind: str = "rkl", alpha: float = 0.1,
                     temperature: float = 1.0) -> torch.Tensor:
    """Per-position divergence, shape ``student_logits.shape[:-1]``.

    ``alpha`` is only used by the skew divergences and must satisfy 0 <= alpha < 1;
    alpha = 0 recovers the plain divergence.
    """
    if kind not in DIVERGENCES:
        raise ValueError(f"kind must be one of {DIVERGENCES}, got {kind!r}")
    log_q, log_p = _shared_log_probs(student_logits, teacher_logits, temperature)
    if kind == "fkl":
        return _kl(log_p, log_q)
    if kind == "rkl":
        return _kl(log_q, log_p)
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")
    if kind == "skl":
        mix = log_q if alpha == 0.0 else _log_mix(log_p, log_q, alpha)
        return _kl(log_p, mix)
    mix = log_p if alpha == 0.0 else _log_mix(log_q, log_p, alpha)
    return _kl(log_q, mix)


def _per_sequence(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    counts = mask.sum(-1)
    return (values * mask).sum(-1) / counts.clamp_min(1.0)


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      mask: torch.Tensor, kind: str = "rkl", alpha: float = 0.1,
                      temperature: float = 1.0,
                      sample_weights: torch.Tensor | None = None,
                      scale_by_temperature_sq: bool = True) -> torch.Tensor:
    """Scalar distillation loss over the response tokens.

    Divergence is averaged over valid tokens of each sequence, then over sequences
    (optionally weighted, e.g. by :func:`per_sample_weights` for rare classes).
    Sequences with no valid tokens contribute nothing. With temperature T != 1 the
    loss is multiplied by T**2 so gradient scale stays comparable (Hinton et al.).
    """
    if mask.shape != student_logits.shape[:-1]:
        raise ValueError("mask must match logits without the vocab dimension")
    per_tok = token_divergence(student_logits, teacher_logits, kind, alpha, temperature)
    per_seq = _per_sequence(per_tok, mask)
    has_tokens = (mask.sum(-1) > 0).to(per_seq.dtype)
    w = has_tokens if sample_weights is None else has_tokens * sample_weights.to(per_seq.dtype)
    loss = (per_seq * w).sum() / w.sum().clamp_min(torch.finfo(per_seq.dtype).tiny)
    if scale_by_temperature_sq and temperature != 1.0:
        loss = loss * temperature ** 2
    return loss


def _coarse_log_probs(top_log_probs: torch.Tensor, eps: float) -> torch.Tensor:
    """Append a "rest of the vocabulary" bucket: (..., k) -> (..., k + 1) log-probs."""
    rest = (1.0 - top_log_probs.exp().sum(-1)).clamp_min(eps).log()
    return torch.cat([top_log_probs, rest.unsqueeze(-1)], dim=-1)


def topk_distillation_loss(student_logits: torch.Tensor, teacher_topk_ids: torch.Tensor,
                           teacher_topk_logprobs: torch.Tensor, mask: torch.Tensor,
                           kind: str = "rkl", alpha: float = 0.1,
                           sample_weights: torch.Tensor | None = None,
                           eps: float = 1e-6) -> torch.Tensor:
    """Distillation against a cached top-k teacher (offline KD).

    Storing full teacher distributions (152k floats per token) is impossible, so the
    cache keeps the teacher's k most likely tokens and their log-probabilities. Both
    distributions are then collapsed onto the same k + 1 outcomes — the teacher's k
    tokens plus one bucket for everything else — and the chosen divergence is taken on
    those. By the data-processing inequality the collapsed divergence never exceeds the
    full one, and it equals it when the teacher's top-k holds all its mass.

    Shapes: student_logits (B, T, V); teacher_topk_ids / _logprobs (B, T, k); mask (B, T).
    Cached values are at temperature 1, so no temperature argument here.
    """
    if teacher_topk_ids.shape != teacher_topk_logprobs.shape:
        raise ValueError("teacher top-k ids and log-probs must have the same shape")
    if teacher_topk_ids.shape[:-1] != student_logits.shape[:-1]:
        raise ValueError("teacher top-k must align with student logits")
    if mask.shape != student_logits.shape[:-1]:
        raise ValueError("mask must match logits without the vocab dimension")
    if int(teacher_topk_ids.max()) >= student_logits.shape[-1]:
        raise ValueError("teacher token id outside the student vocabulary")
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    s_top = student_log_probs.gather(-1, teacher_topk_ids.long())
    s_coarse = _coarse_log_probs(s_top, eps)
    t_coarse = _coarse_log_probs(teacher_topk_logprobs.float().detach(), eps)
    per_tok = token_divergence(s_coarse, t_coarse, kind, alpha, temperature=1.0)
    per_seq = _per_sequence(per_tok, mask)
    has_tokens = (mask.sum(-1) > 0).to(per_seq.dtype)
    w = has_tokens if sample_weights is None else has_tokens * sample_weights.to(per_seq)
    return (per_seq * w).sum() / w.sum().clamp_min(torch.finfo(per_seq.dtype).tiny)


def sequence_cross_entropy(student_logits: torch.Tensor, labels: torch.Tensor,
                           ignore_index: int = IGNORE_INDEX,
                           sample_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Token cross-entropy against ground-truth labels (aligned, not shifted).

    Without ``sample_weights`` this is the plain mean over valid tokens. With them, the
    loss is averaged within each sequence first, then across sequences by weight —
    the same weighting :func:`distillation_loss` uses, so rare classes count the same
    way in both terms.
    """
    flat = F.cross_entropy(student_logits.float().reshape(-1, student_logits.shape[-1]),
                           labels.reshape(-1), ignore_index=ignore_index, reduction="none")
    if sample_weights is None:
        valid = labels.reshape(-1).ne(ignore_index)
        return flat[valid].sum() / valid.sum().clamp_min(1)
    per_tok = flat.reshape(labels.shape)
    mask = labels.ne(ignore_index)
    per_seq = _per_sequence(per_tok, mask)
    w = (mask.sum(-1) > 0).to(per_seq.dtype) * sample_weights.to(per_seq)
    return (per_seq * w).sum() / w.sum().clamp_min(torch.finfo(per_seq.dtype).tiny)


def shift_for_causal_lm(logits: torch.Tensor, labels: torch.Tensor,
                        ignore_index: int = IGNORE_INDEX
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn raw causal-LM outputs into aligned (logits, labels, mask).

    Position t's logits predict token t+1, so drop the last logit and the first label.
    Label positions equal to ``ignore_index`` (prompt, image and padding tokens) are
    masked out.
    """
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    return shifted_logits, shifted_labels, shifted_labels.ne(ignore_index)


def class_balanced_weights(class_counts: Mapping[str, int],
                           beta: float = 0.999) -> dict[str, float]:
    """Class-balanced weights from the effective number of samples.

    w_c ∝ (1 - beta) / (1 - beta ** n_c)  — Cui et al., "Class-Balanced Loss Based on
    Effective Number of Samples", CVPR 2019. Normalised so the mean weight over
    classes is 1. beta -> 0 gives uniform weights; beta -> 1 approaches inverse frequency.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must satisfy 0 <= beta < 1")
    if not class_counts or any(n <= 0 for n in class_counts.values()):
        raise ValueError("class_counts must be non-empty with positive counts")
    raw = {c: (1.0 - beta) / (1.0 - beta ** n) if beta > 0 else 1.0
           for c, n in class_counts.items()}
    mean = sum(raw.values()) / len(raw)
    return {c: w / mean for c, w in raw.items()}


def per_sample_weights(labels: Sequence[str], weights: Mapping[str, float],
                       default: float = 1.0) -> torch.Tensor:
    """Look up a weight for each sample's class label."""
    return torch.tensor([float(weights.get(c, default)) for c in labels])
