"""Confidence scores for the edge student's answers.

All scores lie in [0, 1]; higher means more confident. They use only quantities the
edge model already produces while generating (token log-probabilities, or the logits
of "yes"/"no"), so scoring adds no extra forward pass. NumPy-only on purpose: the same
code runs on the device.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

SEQUENCE_METHODS = ("mean_prob", "min_prob")


def sequence_confidence(token_logprobs: Sequence[float], method: str = "mean_prob") -> float:
    """Confidence of one generated answer from its token log-probabilities.

    ``mean_prob``: geometric-mean token probability, exp(mean log p). Length-neutral.
    ``min_prob``:  probability of the least likely token — a single weak token (say a
    guessed disease name) is enough to flag the answer.
    """
    lp = np.asarray(token_logprobs, dtype=np.float64)
    if lp.ndim != 1 or lp.size == 0:
        raise ValueError("token_logprobs must be a non-empty 1-D sequence")
    if np.any(lp > 1e-9):
        raise ValueError("log-probabilities must be <= 0")
    if method == "mean_prob":
        return float(np.exp(lp.mean()))
    if method == "min_prob":
        return float(np.exp(lp.min()))
    raise ValueError(f"method must be one of {SEQUENCE_METHODS}")


def batch_sequence_confidence(batch: Iterable[Sequence[float]],
                              method: str = "mean_prob") -> np.ndarray:
    """:func:`sequence_confidence` over a ragged batch of answers."""
    return np.array([sequence_confidence(x, method) for x in batch], dtype=np.float64)


def entropy_confidence(token_entropies: Sequence[float], vocab_size: int) -> float:
    """1 - mean(H_t) / log(V): 1 when every token is certain, 0 when uniform.

    ``token_entropies`` are per-token predictive entropies in nats.
    """
    h = np.asarray(token_entropies, dtype=np.float64)
    if h.ndim != 1 or h.size == 0:
        raise ValueError("token_entropies must be a non-empty 1-D sequence")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    return float(np.clip(1.0 - h.mean() / np.log(vocab_size), 0.0, 1.0))


def yes_no_confidence(logit_yes: float | np.ndarray,
                      logit_no: float | np.ndarray) -> np.ndarray:
    """Confidence for closed questions: max(P(yes), P(no)) over the two options.

    Uses the logits of the first answer token restricted to "yes"/"no". Ranges from
    0.5 (undecided) to 1. Vectorised.
    """
    y = np.asarray(logit_yes, dtype=np.float64)
    n = np.asarray(logit_no, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.abs(y - n)))
