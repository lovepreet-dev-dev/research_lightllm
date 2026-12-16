"""Library selection with a fixed horizon and an originally-correct calibration cohort."""
from dataclasses import dataclass
from math import exp, lgamma, log, log1p

import numpy as np


def lower_tail(n, probability, limit):
    """Binomial CDF for the low error counts used in this study."""
    if limit < 0:
        return 0.0
    if limit >= n or probability == 0:
        return 1.0
    if probability == 1:
        return 0.0
    return sum(exp(lgamma(n+1) - lgamma(j+1) - lgamma(n-j+1) +
                   j*log(probability) + (n-j)*log1p(-probability)) for j in range(limit+1))


def upper_bound(errors, total, delta=.05):
    if not total or errors == total:
        return 1.0
    lo, hi = 0., 1.
    for _ in range(52):
        mid = (lo + hi)/2
        if lower_tail(total, mid, errors) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def threshold(scores, wrong, alpha=.02, delta=.05):
    """One row per originally correct calibration group, one column per release."""
    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError("Invalid risk or failure budget")
    if scores.shape != wrong.shape or scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Misaligned or nonfinite calibration data")
    n = len(scores)
    if lower_tail(n, alpha, 0) > delta:
        return np.inf
    # Largest permissible number of exceedances, using a strict switch.
    r = 0
    while r+1 < n and lower_tail(n, alpha, r+1) <= delta:
        r += 1
    harm = np.where(wrong, scores, -np.inf).max(axis=1)
    return np.sort(harm)[n-1-r]


def rank(features, ids, queries):
    """Highest photo similarity per class. Class IDs are sorted for stable ties."""
    cats = np.array(sorted(ids))
    support = np.array([ids[c] for c in cats])
    if len(np.unique(support)) != support.size or np.intersect1d(support, queries).size:
        raise ValueError("Overlapping support and query sets")
    sims = features[queries] @ features[support.ravel()].T
    sims = sims.reshape(len(queries), len(cats), -1)
    scores = sims.max(axis=2)
    winner = np.argmax(scores, axis=1)
    first = scores.max(axis=1)
    gap = first-np.partition(scores, -2, axis=1)[:, -2] if len(cats)>1 else np.zeros(len(first))
    best = sims[np.arange(len(queries)), winner]
    agreement = np.sort(best, axis=1)[:, -2:].mean(axis=1)
    return cats, scores, winner, first, gap, agreement


def compare(features, hosts, base, additions, reference, reference_labels, queries):
    """No query labels enter this function. Only reference cases supply labels."""
    if np.intersect1d(reference, queries).size or set(base) & set(additions):
        raise ValueError("Reference/query or class overlap")
    joined = np.concatenate([queries, reference]).astype(int)
    old, _, oi, b, old_gap, _ = rank(features, base, joined)
    new, scores, ni, a, new_gap, agree = rank(features, additions, joined)
    n = len(queries)
    original = old[oi]
    valid = original[n:] == reference_labels
    if not valid.any():
        raise ValueError("No correct reference cases")
    margins = (scores[n:] - b[n:, None])[valid]
    ref_host = hosts[original[n:][valid]]
    query_host = hosts[original[:n]]
    global_features = np.column_stack([a-b, b, old_gap, new_gap, agree, np.full(len(a), len(new))])[:n]
    local = np.zeros((n, 4))
    for c in np.unique(ni[:n]):
        subset = np.flatnonzero(ni[:n] == c)
        d = margins[:, c]
        hits = d[:, None] >= global_features[subset, 0]
        u = (1 + hits.sum(axis=0)) / (1 + len(d))
        displacement = (d > 0).mean()
        same = ref_host[:, None] == query_host[subset]
        count = same.sum(axis=0)
        tail = ((hits & same).sum(axis=0) + 20*u) / (count + 20)
        rate = (((d[:, None] > 0) & same).sum(axis=0) + 20*displacement) / (count + 20)
        local[subset] = np.column_stack([-np.log(u), np.full(len(u), displacement), -np.log(tail), rate])
    if len(np.unique(hosts)) == 1:
        local = local[:, :2]
    expanded = np.where(a > b, new[ni], original)
    return original[:n], expanded[:n], np.column_stack([global_features, local])


@dataclass
class Router:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def score(self, features):
        z = (features[:, :len(self.center)] - self.center)/self.scale
        return self.weights[0] + z @ self.weights[1:]


def fit(features, labels):
    """Newton fit, class-balanced mean logistic loss plus .001 times squared slopes."""
    center, scale = features.mean(0), features.std(0)
    scale[scale < 1e-10] = 1
    z = np.column_stack([np.ones(len(labels)), (features-center)/scale])
    counts = np.bincount(labels.astype(int), minlength=2)
    if counts.min() == 0:
        raise ValueError("Need both outcomes")
    weights = .5 / counts[labels.astype(int)]
    coef = np.zeros(z.shape[1])
    penalty = np.diag([0] + [.002]*features.shape[1])
    for _ in range(80):
        prob = 1/(1 + np.exp(-np.clip(z @ coef, -35, 35)))
        grad = z.T @ (weights*(prob-labels)) + penalty @ coef
        hess = z.T @ (z*(weights*prob*(1-prob))[:, None]) + penalty
        step = np.linalg.solve(hess, grad)
        coef -= step
        if np.max(np.abs(step)) < 1e-8:
            return Router(center, scale, coef)
    raise RuntimeError("No convergence")


def simulate(features, hosts, base_pool, labels, rng):
    xs, ys, cases = [], [], []
    for _ in range(40):
        cats = rng.permutation(sorted(base_pool))
        withheld = set(cats[:max(1, len(cats)//3)])
        old, new, refs, queries = {}, {}, [], []
        for c in cats:
            indices = rng.permutation(base_pool[c])
            queries.extend(indices[-5:])
            if c in withheld:
                new[c] = indices[:5]
            else:
                old[c] = indices[:10]
                refs.extend(indices[10:20])
        queries = np.asarray(queries)
        base, expanded, x = compare(features, hosts, old, new, refs, labels[refs], queries)
        truth = labels[queries]
        success = (expanded == truth) & (base != truth)
        failure = (base == truth) & (expanded != truth)
        use = success | failure
        xs.append(x[use])
        ys.append(success[use].astype(float))
        cases.append(queries[use])
    x, y, groups = np.concatenate(xs), np.concatenate(ys), np.concatenate(cases)
    support = [len(np.unique(groups[y == v])) for v in (0, 1)]
    if min(support) < 30:
        return {}, support
    return {"global":fit(x[:, :6], y), "local":fit(x, y)}, support
