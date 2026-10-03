"""When to hand a query from the edge student to the cloud teacher.

The edge model always answers first. If its confidence is below a threshold, the
query is escalated: the image and question are sent to the cloud teacher, whose answer
replaces the edge answer. The threshold is chosen on a calibration split to hit a
target escalation rate (a bandwidth / cost budget), then frozen for the test split.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def calibrate_threshold(confidences: np.ndarray, escalation_rate: float) -> float:
    """Threshold t such that about ``escalation_rate`` of calibration items have conf < t.

    Returns -inf for rate 0 (never escalate) and +inf for rate 1 (always escalate).
    With tied confidences the realised rate on new data can differ from the target;
    use :func:`escalate_lowest` when an exact count is needed.
    """
    c = np.asarray(confidences, dtype=np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("confidences must be a non-empty 1-D array")
    if not 0.0 <= escalation_rate <= 1.0:
        raise ValueError("escalation_rate must be in [0, 1]")
    if escalation_rate == 0.0:
        return float("-inf")
    if escalation_rate == 1.0:
        return float("inf")
    return float(np.quantile(c, escalation_rate, method="higher"))


def route(confidences: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask: True where the query is escalated (confidence < threshold)."""
    return np.asarray(confidences, dtype=np.float64) < threshold


def escalate_lowest(confidences: np.ndarray, escalation_rate: float) -> np.ndarray:
    """Escalate exactly round(rate * n) least-confident items (ties broken by index)."""
    c = np.asarray(confidences, dtype=np.float64)
    if not 0.0 <= escalation_rate <= 1.0:
        raise ValueError("escalation_rate must be in [0, 1]")
    k = int(round(escalation_rate * c.size))
    mask = np.zeros(c.size, dtype=bool)
    if k:
        mask[np.argsort(c, kind="stable")[:k]] = True
    return mask


def cascade_scores(student_scores: np.ndarray, teacher_scores: np.ndarray,
                   escalate: np.ndarray) -> np.ndarray:
    """Per-item quality of the combined system: teacher where escalated, else student."""
    s = np.asarray(student_scores, dtype=np.float64)
    t = np.asarray(teacher_scores, dtype=np.float64)
    e = np.asarray(escalate, dtype=bool)
    if not (s.shape == t.shape == e.shape):
        raise ValueError("student, teacher and escalate must have the same shape")
    return np.where(e, t, s)


@dataclass(frozen=True)
class CostModel:
    """Per-query cost of the edge-first cascade.

    Every query pays ``edge_latency_s``. An escalated query additionally pays the
    network round trip and the cloud model's latency, and uploads
    ``uplink_bytes`` (the image plus question).
    """
    edge_latency_s: float
    cloud_latency_s: float
    network_rtt_s: float
    uplink_bytes: int

    def summarise(self, escalate: np.ndarray) -> dict[str, float]:
        e = np.asarray(escalate, dtype=bool)
        if e.size == 0:
            raise ValueError("escalate must be non-empty")
        per_query = self.edge_latency_s + e * (self.network_rtt_s + self.cloud_latency_s)
        return {
            "escalation_rate": float(e.mean()),
            "mean_latency_s": float(per_query.mean()),
            "p95_latency_s": float(np.percentile(per_query, 95)),
            "uplink_bytes_per_query": float(e.mean() * self.uplink_bytes),
        }
