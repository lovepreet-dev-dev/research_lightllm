"""Certified differential diagnosis (plan 14, CanDx): candidate pools, split-conformal LAC sets, action policy.

The coverage guarantee needs calibration and test items to be exchangeable: it holds for seen categories
(calibration on held-out seen-category images); on images of new categories coverage is only measured.

A diagnosis question gets a small *pool* of candidate names. Each pool entry has a probability p; the student
pool uses the softmax of the mean token log-probability of answering with each name. Split-conformal LAC sets
(Sadinle, Lei & Wasserman 2019):

* nonconformity of a calibration item = 1 - p(true name); when no pool entry is a correct name the true
  diagnosis is unreachable and the score is +inf (the item still counts, which keeps the guarantee honest);
* q = the ceil((n + 1)(1 - alpha))-th smallest calibration score (+inf when that rank exceeds n);
* prediction set = pool entries with 1 - p <= q. An item is covered when its score <= q, so with exchangeable
  calibration and test items P(covered) >= 1 - alpha (an infinite q means "every possible label").

Action policy (bounded autonomy): set of size 1 -> answer; size 2-3 -> differential (short list for the farmer or
an expert to confirm); empty, larger, or q = +inf -> escalate. Harm = a direct answer that is wrong.

Baseline pools: :func:`sampling_pool` (10 student samples clustered by official F1 >= 0.5, frequency as
probability) and :func:`memory_pool` (memory candidates, softmax of similarity / 0.05).

"Correct name" everywhere = official token F1 (Agri-LLaVA metric) >= 0.5 against any gold name of the category.
NumPy only.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from agrivlm.third_party.agri_llava_eval.evaluate_metrics import calculate_f1score
from agrivlm.third_party.agri_llava_eval.glossary import normalize_word

MATCH = 0.5               # official F1 threshold for "same name"
MEMORY_TEMPERATURE = 0.05  # fixed in advance (README, plan 14)
ANSWER, DIFFERENTIAL, ESCALATE = "answer", "differential", "escalate"
ACTIONS = (ANSWER, DIFFERENTIAL, ESCALATE)


# ------------------------------------------------------------------------------------------- names
def name_f1(pred: str, ref: str) -> float:
    """Official Agri-LLaVA token F1 (prediction first, reference second), as in ``score_official``."""
    p, r = normalize_word(str(pred).lower()), normalize_word(str(ref).lower())
    if not p.strip() or not r.strip():
        return 0.0
    return float(calculate_f1score(p, r)[0])


def max_f1(pred: str, golds: Sequence[str]) -> float:
    return max((name_f1(pred, g) for g in golds), default=0.0)


def is_correct(pred: str, golds: Sequence[str], thr: float = MATCH) -> bool:
    return max_f1(pred, golds) >= thr


def dedupe(names: Sequence[str], thr: float = MATCH) -> list[int]:
    """Indices of the names kept: a name is dropped when it matches (F1 >= thr, either direction) an earlier kept one."""
    keep: list[int] = []
    for i, n in enumerate(names):
        if not str(n).strip():
            continue
        if any(max(name_f1(n, names[j]), name_f1(names[j], n)) >= thr for j in keep):
            continue
        keep.append(i)
    return keep


def softmax(x, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / float(temperature)
    if z.size == 0:
        return z
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ------------------------------------------------------------------------------------------- pools
def student_pool(pool: Sequence[dict], thr: float = MATCH) -> tuple[list[str], np.ndarray, list[str]]:
    """CanDx pool from ``<model>_cand_<memory>.jsonl``: dedupe (first kept: memory entries come first), then
    p = softmax of mean token log-prob (sum_logprob / n_tokens). Returns (names, p, sources)."""
    names = [str(e["name"]) for e in pool]
    keep = dedupe(names, thr)
    scores = [float(pool[i]["sum_logprob"]) / max(1, int(pool[i]["n_tokens"])) for i in keep]
    return [names[i] for i in keep], softmax(scores), [str(pool[i].get("source", "")) for i in keep]


def sampling_pool(samples: Sequence[str], thr: float = MATCH) -> tuple[list[str], np.ndarray]:
    """Cluster samples greedily (a sample joins the first cluster whose representative it matches, either F1
    direction >= thr); representative = first sample of the cluster; p = cluster frequency."""
    reps: list[str] = []
    counts: list[int] = []
    for s in samples:
        s = str(s)
        if not s.strip():
            continue
        for j, r in enumerate(reps):
            if max(name_f1(s, r), name_f1(r, s)) >= thr:
                counts[j] += 1
                break
        else:
            reps.append(s)
            counts.append(1)
    c = np.asarray(counts, dtype=np.float64)
    return reps, (c / c.sum() if c.size else c)


def memory_pool(candidates: Sequence[dict], temperature: float = MEMORY_TEMPERATURE,
                thr: float = MATCH) -> tuple[list[str], np.ndarray]:
    """Memory candidates only (no VLM): p = softmax(similarity / temperature) after name dedupe."""
    names = [str(c["name"]) for c in candidates]
    keep = dedupe(names, thr)
    return [names[i] for i in keep], softmax([float(candidates[i]["sim"]) for i in keep], temperature)


# ------------------------------------------------------------------------------------- conformal LAC
def nonconformity(probs, correct) -> float:
    """1 - max p over the correct pool entries; +inf when no entry is correct (truth unreachable)."""
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    if p.size == 0 or not c.any():
        return math.inf
    return float(1.0 - p[c].max())


def lac_quantile(cal_scores, alpha: float) -> float:
    """Split-conformal threshold with the finite-sample correction: the ceil((n+1)(1-alpha))-th smallest score,
    +inf when that rank exceeds n (or n = 0)."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    if n == 0 or k > n:
        return math.inf
    return float(s[max(k, 1) - 1])


def lac_set(probs, qhat: float) -> np.ndarray:
    """Boolean mask of the pool entries in the prediction set (1 - p <= q)."""
    p = np.asarray(probs, dtype=np.float64)
    if math.isinf(qhat):
        return np.ones(p.size, bool)
    return (1.0 - p) <= qhat + 1e-12


def action(set_size: int, qhat: float = 0.0) -> str:
    if math.isinf(qhat) or set_size < 1 or set_size > 3:
        return ESCALATE
    return ANSWER if set_size == 1 else DIFFERENTIAL


class Item:
    """One diagnosis query: pool names, probabilities, and which entries are correct."""

    __slots__ = ("names", "probs", "correct", "score")

    def __init__(self, names: Sequence[str], probs, correct):
        self.names = list(names)
        self.probs = np.asarray(probs, dtype=np.float64)
        self.correct = np.asarray(correct, dtype=bool)
        self.score = nonconformity(self.probs, self.correct)

    @classmethod
    def from_pool(cls, names: Sequence[str], probs, golds: Sequence[str], thr: float = MATCH) -> "Item":
        return cls(names, probs, [is_correct(n, golds, thr) for n in names])


def evaluate(items: Sequence[Item], qhat: float) -> dict:
    """Coverage, mean set size, action shares and wrong direct answers (fractions of the items).

    ``coverage`` follows the conformal convention (q = +inf covers everything, also an unreachable truth);
    ``truth_in_set`` counts only items whose pool really holds a correct name inside the set."""
    n = len(items)
    if n == 0:
        return {"n": 0}
    cov = sizes = wrong = found = 0.0
    acts = {a: 0 for a in ACTIONS}
    for it in items:
        m = lac_set(it.probs, qhat)
        size = int(m.sum())
        a = action(size, qhat)
        acts[a] += 1
        cov += float(it.score <= qhat)
        found += float(bool(it.correct[m].any()))
        sizes += size
        if a == ANSWER and not bool(it.correct[m].any()):
            wrong += 1
    return {"n": n, "coverage": cov / n, "truth_in_set": found / n, "set_size": sizes / n, "wrong_answer": wrong / n,
            **{f"share_{a}": acts[a] / n for a in ACTIONS}}


def calibrate_evaluate(cal: Sequence[Item], test: Sequence[Item], alpha: float) -> dict:
    q = lac_quantile([it.score for it in cal], alpha)
    return {"qhat": q, "n_cal": len(cal), **evaluate(test, q)}


def split_coverage(scores, alpha: float, n_splits: int = 1000, frac: float = 0.5, seed: int = 0,
                   sizes=None) -> dict:
    """Validity check: repeatedly split one exchangeable pool into calibration / evaluation halves.

    ``scores``: nonconformity of each pool item. ``sizes``: optional callable (index array, qhat) -> mean set
    size of those items. Returns per-split coverage (array) and its mean."""
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    n_cal = int(round(frac * n))
    rng = np.random.default_rng(seed)
    cov = np.empty(n_splits)
    size = np.full(n_splits, np.nan)
    for b in range(n_splits):
        perm = rng.permutation(n)
        ci, ei = perm[:n_cal], perm[n_cal:]
        q = lac_quantile(s[ci], alpha)
        cov[b] = float((s[ei] <= q).mean()) if ei.size else np.nan
        if sizes is not None:
            size[b] = sizes(ei, q)
    return {"coverage": cov, "mean_coverage": float(np.nanmean(cov)), "set_size": size}


# ------------------------------------------------------------- Addendum A: open-world differential (NONE option)
# Label space = pool ∪ {NONE}; the true label is NONE when no pool entry is a correct name. p(NONE) comes from a
# logistic model on (top memory similarity, top student pool probability), fitted on other folds' novel images;
# pool entries get (1 - p(NONE)) * p_student. Calibration is at the category level (new diseases): either one random
# image per calibration category (two-layer subsampling, Dunn, Wasserman & Ramdas 2022; finite-sample valid) or all
# images weighted 1/n per category (pooled weighted quantile; approximate).
NONE = "NONE"


def fit_logistic(X, y, l2: float = 1e-3, iters: int = 100, tol: float = 1e-10) -> np.ndarray:
    """L2-penalised logistic regression by Newton steps (intercept first, not penalised). Returns beta."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Z = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(Z.shape[1])
    pen = np.full(Z.shape[1], l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ beta, -35, 35)))
        g = Z.T @ (p - y) + pen * beta
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < tol:
            break
    return beta


def predict_logistic(beta, X) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=np.float64)])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ np.asarray(beta), -35, 35)))


def open_world_item(names: Sequence[str], p_student, correct, p_none: float) -> Item:
    """Item over [NONE] + pool: p = [p_none, (1 - p_none) * p_student]; NONE is correct iff no pool entry is."""
    c = np.asarray(correct, dtype=bool)
    p = np.concatenate([[p_none], (1.0 - p_none) * np.asarray(p_student, dtype=np.float64)])
    return Item([NONE] + list(names), p, np.concatenate([[not c.any()], c]))


def weighted_lac_quantile(scores, groups, alpha: float) -> float:
    """Pooled weighted quantile: each of the m calibration categories has mass 1 spread evenly over its images; a
    test category adds mass 1 at +inf; q = smallest score whose cumulative mass reaches (1 - alpha)(m + 1)."""
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.size == 0:
        return math.inf
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    m = cnt.size
    order = np.argsort(s, kind="stable")
    cum = np.cumsum(w[order])
    k = np.searchsorted(cum, (1.0 - alpha) * (m + 1) - 1e-9)
    return math.inf if k >= s.size else float(s[order][k])


def subsample_lac_quantile(scores, groups, alpha: float, rng: np.random.Generator) -> float:
    """Two-layer subsampling: one random image per calibration category, then the ordinary LAC quantile."""
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    pick = [rng.choice(np.where(g == u)[0]) for u in np.unique(g)]
    return lac_quantile(s[pick], alpha)


class OWArrays:
    """Padded arrays of open-world items (column 0 = NONE) for fast evaluation over many thresholds."""

    def __init__(self, items: Sequence[Item]):
        k = max([it.probs.size for it in items] + [1])
        self.P = np.full((len(items), k), -1.0)      # padding: 1 - (-1) = 2 > any finite threshold
        self.Cr = np.zeros((len(items), k), bool)
        self.valid = np.zeros((len(items), k), bool)
        for j, it in enumerate(items):
            n = it.probs.size
            self.P[j, :n], self.Cr[j, :n], self.valid[j, :n] = it.probs, it.correct, True
        self.score = np.array([it.score for it in items])

    def evaluate(self, idx, qhat: float) -> dict:
        """Coverage (truth label, NONE included, in the set), truth in set (a real correct name in the set), set
        size, actions (NONE in set or > 3 names or no name -> escalate; 1 name -> answer; 2-3 -> differential),
        wrong direct answers; fractions of the items idx."""
        idx = np.asarray(idx)
        if idx.size == 0:
            return {"n": 0}
        P, Cr, V = self.P[idx], self.Cr[idx], self.valid[idx]
        mask = V.copy() if math.isinf(qhat) else ((1.0 - P) <= qhat + 1e-12) & V
        none_in = mask[:, 0]
        names = mask[:, 1:].sum(1)
        truth = (mask[:, 1:] & Cr[:, 1:]).any(1)
        esc = none_in | (names > 3) | (names == 0)
        ans = ~esc & (names == 1)
        dif = ~esc & (names >= 2)
        return {"n": int(idx.size), "coverage": float((mask & Cr).any(1).mean()), "truth_in_set": float(truth.mean()),
                "set_size": float(mask.sum(1).mean()), "share_answer": float(ans.mean()),
                "share_differential": float(dif.mean()), "share_escalate": float(esc.mean()),
                "wrong_answer": float((ans & ~truth).mean())}


def category_splits(arr: OWArrays, groups, alphas=(0.1, 0.2), n_splits: int = 1000, seed: int = 0) -> dict:
    """Random calibration/test halves of the categories (category-level exchangeability). For each split:
    ``subsample`` (one random image per calibration category; finite-sample valid) and ``weighted`` (all images,
    1/n per category) thresholds, evaluated on every test-half image. Returns {method: {alpha: [eval dict per split]}}."""
    g = np.asarray(groups)
    cats = np.unique(g)
    rng = np.random.default_rng(seed)
    out = {m: {a: [] for a in alphas} for m in ("subsample", "weighted")}
    for _ in range(n_splits):
        perm = rng.permutation(cats)
        cal_c = perm[:cats.size // 2]
        is_cal = np.isin(g, cal_c)
        ci, ti = np.where(is_cal)[0], np.where(~is_cal)[0]
        pick = np.array([rng.choice(ci[g[ci] == c]) for c in cal_c], dtype=int)
        for a in alphas:
            out["subsample"][a].append(arr.evaluate(ti, lac_quantile(arr.score[pick], a)))
            out["weighted"][a].append(arr.evaluate(ti, weighted_lac_quantile(arr.score[ci], g[ci], a)))
    return out


# ------------------------------------------------------------ Addendum B (post hoc): conditional-logit re-ranking
def conditional_logit_probs(w, X) -> np.ndarray:
    """Softmax over the pool entries of X @ w (X: entries x features)."""
    return softmax(np.asarray(X, dtype=np.float64) @ np.asarray(w, dtype=np.float64))


def _cl_objective(w, Xs, Cs, l2):
    ll = 0.0
    for X, c in zip(Xs, Cs):
        z = X @ w
        zmax = z.max()
        lse = zmax + math.log(np.exp(z - zmax).sum())
        zc = z[c]
        ll += zc.max() + math.log(np.exp(zc - zc.max()).sum()) - lse
    return -ll + 0.5 * l2 * float(w @ w)


def fit_conditional_logit(Xs: Sequence, correct: Sequence, l2: float = 1e-3, iters: int = 100,
                          tol: float = 1e-9) -> np.ndarray:
    """Conditional logit (softmax over each item's pool entries; no intercept), maximising the log of the total
    probability of the correct entries, L2 penalty l2. Newton steps with the Fisher information and step halving.
    Items without a correct entry are ignored."""
    Xs = [np.asarray(X, dtype=np.float64) for X in Xs]
    Cs = [np.asarray(c, dtype=bool) for c in correct]
    keep = [i for i, c in enumerate(Cs) if c.any() and c.size == len(Xs[i])]
    Xs, Cs = [Xs[i] for i in keep], [Cs[i] for i in keep]
    d = Xs[0].shape[1] if Xs else 0
    w = np.zeros(d)
    if not Xs:
        return w
    f = _cl_objective(w, Xs, Cs, l2)
    for _ in range(iters):
        g = l2 * w
        H = l2 * np.eye(d) + 1e-9 * np.eye(d)
        for X, c in zip(Xs, Cs):
            p = softmax(X @ w)
            q = np.where(c, p, 0.0)
            q = q / q.sum() if q.sum() > 0 else np.where(c, 1.0 / c.sum(), 0.0)
            g -= X.T @ (q - p)
            mu = p @ X
            H += (X * p[:, None]).T @ X - np.outer(mu, mu)
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-6:
            w_new = w - t * step
            f_new = _cl_objective(w_new, Xs, Cs, l2)
            if f_new <= f + 1e-12:
                break
            t /= 2
        if t <= 1e-6:
            break
        done = np.abs(w_new - w).max() < tol
        w, f = w_new, f_new
        if done:
            break
    return w
