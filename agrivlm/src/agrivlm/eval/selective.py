"""Does the confidence score actually know when the edge model is wrong?

Two views of the same question:

* **Risk–coverage / AURC** (selective prediction): sort answers by confidence and
  measure the error rate among the k most confident. Lower AURC is better; the
  oracle ranks every correct answer above every wrong one.
* **Cascade curve**: system quality as a function of the fraction of queries
  escalated to the cloud teacher. A useful confidence score must beat *random*
  escalation, whose expected quality is linear in the rate; the oracle, which escalates
  the items where the teacher gains most, is the upper bound.

Scores are per-item quality in [0, 1] (closed: hit; open: F1). For risk-based metrics
``correct`` may also be fractional; risk = 1 - quality.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from agrivlm.routing.policy import cascade_scores, escalate_lowest


def _as_1d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    return a


def risk_coverage(confidences, quality) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and the mean risk (1 - quality) over the k most confident items."""
    c = _as_1d(confidences, "confidences")
    q = _as_1d(quality, "quality")
    if c.shape != q.shape:
        raise ValueError("confidences and quality must have the same shape")
    order = np.argsort(-c, kind="stable")
    risk = 1.0 - q[order]
    k = np.arange(1, c.size + 1)
    return k / c.size, np.cumsum(risk) / k


def aurc(confidences, quality) -> float:
    """Area under the risk–coverage curve (mean of the curve over k = 1..n)."""
    return float(risk_coverage(confidences, quality)[1].mean())


def oracle_aurc(quality) -> float:
    """Best achievable AURC: rank items by their true quality."""
    q = _as_1d(quality, "quality")
    return aurc(q, q)


def auroc(scores, labels) -> float:
    """Probability a positive scores higher than a negative (ties count half).

    Rank-based (Mann–Whitney U) with average ranks. Use e.g. scores = 1 - confidence and
    labels = 1 for questions about unseen disease categories.
    """
    s = _as_1d(scores, "scores")
    y = np.asarray(labels).astype(bool)
    if y.shape != s.shape:
        raise ValueError("scores and labels must have the same shape")
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("labels must contain both classes")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def cascade_curve(confidences, student_quality, teacher_quality,
                  rates: Sequence[float]) -> np.ndarray:
    """Mean system quality when the least-confident fraction ``rate`` is escalated."""
    c = _as_1d(confidences, "confidences")
    return np.array([
        cascade_scores(student_quality, teacher_quality, escalate_lowest(c, r)).mean()
        for r in rates
    ])


def random_cascade_curve(student_quality, teacher_quality,
                         rates: Sequence[float]) -> np.ndarray:
    """Expected quality under uniformly random escalation (the baseline to beat)."""
    s = _as_1d(student_quality, "student_quality").mean()
    t = _as_1d(teacher_quality, "teacher_quality").mean()
    return np.array([(1.0 - r) * s + r * t for r in rates])


def oracle_cascade_curve(student_quality, teacher_quality,
                         rates: Sequence[float]) -> np.ndarray:
    """Upper bound: escalate the items where the teacher improves most, first."""
    s = _as_1d(student_quality, "student_quality")
    t = _as_1d(teacher_quality, "teacher_quality")
    gain = t - s  # escalate largest gain first == "lowest confidence" of -gain
    return cascade_curve(-gain, s, t, rates)
