"""Three-way routing: answer on the edge, escalate to the cloud teacher, or flag for an expert.

A query is flagged as a possibly new pest/disease when its conformal novelty p-value is <= alpha (the
cloud teacher was trained on the same categories, so it cannot help there); otherwise it is escalated when
the edge model's own confidence is below a calibrated threshold (paper 1), else answered on the edge.
"""
from __future__ import annotations

import numpy as np

EDGE, CLOUD, EXPERT = 0, 1, 2


def three_way_route(p_novel, confidence, alpha: float, conf_threshold: float) -> np.ndarray:
    p = np.asarray(p_novel, dtype=np.float64)
    c = np.asarray(confidence, dtype=np.float64)
    if p.shape != c.shape or p.ndim != 1:
        raise ValueError("p_novel and confidence must be 1-D arrays of the same length")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    return np.where(p <= alpha, EXPERT, np.where(c < conf_threshold, CLOUD, EDGE)).astype(np.int8)
