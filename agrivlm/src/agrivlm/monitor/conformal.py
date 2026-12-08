"""Conformal novelty p-values and a test martingale for "a new disease has started to appear".

Nonconformity scores: higher = stranger (e.g. minus the familiarity of an image to the case memory).

* :func:`conformal_pvalues` -- per query, against a fixed in-distribution calibration set. Flagging when
  p <= alpha flags at most about a fraction alpha of in-distribution queries (exchangeability).
* :func:`online_pvalues` + :func:`mixture_martingale` -- a stream of queries. Smoothed conformal p-values
  computed online over calibration + stream are independent and uniform while the stream stays
  exchangeable with the calibration data, so by Ville's inequality the power-mixture martingale exceeds
  1/delta with probability at most delta over the whole (unbounded) stream: a false-alarm guarantee.
  Novel queries get small p-values and make the martingale grow.
"""
from __future__ import annotations

import numpy as np


def _as_1d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    return a


def conformal_pvalues(cal_nc, test_nc) -> np.ndarray:
    """p = (1 + #{calibration scores >= test score}) / (n_cal + 1); small p = unusually strange."""
    cal = np.sort(_as_1d(cal_nc, "cal_nc"))
    t = _as_1d(test_nc, "test_nc")
    ge = cal.size - np.searchsorted(cal, t, side="left")      # calibration scores >= t
    return (1.0 + ge) / (cal.size + 1.0)


def online_pvalues(cal_nc, stream_nc, rng: np.random.Generator) -> np.ndarray:
    """Smoothed conformal p-values of each stream item against calibration + all earlier stream items + itself."""
    bag = list(_as_1d(cal_nc, "cal_nc"))
    out = []
    for a in _as_1d(stream_nc, "stream_nc"):
        bag.append(a)
        b = np.asarray(bag)
        gt, eq = (b > a).sum(), (b == a).sum()
        out.append((gt + rng.random() * eq) / b.size)
    return np.clip(np.asarray(out), 1e-12, 1.0)


def mixture_martingale(pvalues, grid: int = 2000) -> np.ndarray:
    """log M_n of the power-mixture martingale M_n = int_0^1 prod_{i<=n} eps * p_i^(eps-1) d eps, n = 1..N."""
    p = np.clip(_as_1d(pvalues, "pvalues"), 1e-12, 1.0)
    eps = (np.arange(grid) + 0.5) / grid                      # midpoint rule on (0, 1)
    n = np.arange(1, p.size + 1)[:, None]
    slp = np.cumsum(np.log(p))[:, None]
    log_terms = n * np.log(eps)[None, :] + (eps[None, :] - 1.0) * slp
    m = log_terms.max(1, keepdims=True)
    return (m + np.log(np.exp(log_terms - m).mean(1, keepdims=True)))[:, 0]


def first_alarm(log_m, threshold: float, cusum: bool = False) -> int | None:
    """First index where the martingale reaches ``threshold`` (e.g. 1/delta), or None.

    ``cusum=True`` uses M_n / min_{k<n} M_k instead (restarts after losses: faster detection, but only an
    average-run-length guarantee instead of Ville's bound).
    """
    lm = _as_1d(log_m, "log_m")
    if threshold <= 1:
        raise ValueError("threshold must exceed 1")
    if cusum:   # log M_n - min_{0<=k<n} log M_k, with log M_0 = 0
        lm = lm - np.minimum.accumulate(np.concatenate([[0.0], lm[:-1]]))
    stat = lm
    hit = np.where(stat >= np.log(threshold))[0]
    return int(hit[0]) if hit.size else None
