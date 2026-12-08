"""Case memory: labelled cases (image embedding + question/answer turns) that the edge model can look back at.

Embeddings come from a frozen image encoder (the student's own vision tower or CLIP) and are L2-normalised,
so a dot product is a cosine similarity. Nothing is trained: adding a disease the model has never seen is
appending its labelled images to the memory.

Three uses, all from one similarity search per query:
* familiarity  -- mean of the top-k similarities to memory images ("have I seen anything like this?");
* calibration  -- leave-one-image-out familiarity of the memory's own images (in-distribution reference
                  scores for conformal p-values, no novel examples needed);
* support      -- how much the answers of the nearest cases agree with the edge model's generated answer.
"""
from __future__ import annotations

import string
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

_STOP = {"a", "an", "the", "of", "in", "on", "is", "are", "and"}
_PUNCT = str.maketrans("", "", string.punctuation)


def _normalise_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("embeddings must be a 2-D array")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero embedding")
    return x / n


def topk_mean(sims: np.ndarray, k: int = 1) -> np.ndarray:
    """Row-wise mean of the k largest entries (-inf entries are excluded items)."""
    s = np.asarray(sims, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] == 0:
        raise ValueError("sims must be a non-empty 2-D array")
    k = min(k, s.shape[1])
    top = -np.sort(-s, axis=1)[:, :k]
    if np.isneginf(top).any():
        raise ValueError("fewer than k usable memory items for some row")
    return top.mean(1)


def loo_familiarity(emb: np.ndarray, k: int = 1, groups: Sequence[str] | None = None) -> np.ndarray:
    """Familiarity of every memory image against the rest of the memory (leave-one-out).

    ``groups`` (e.g. image ids): items of the same group are also left out, so duplicate rows of one image
    never vouch for each other.
    """
    e = _normalise_rows(emb)
    s = e @ e.T
    if groups is None:
        np.fill_diagonal(s, -np.inf)
    else:
        g = np.asarray(groups)
        s[g[:, None] == g[None, :]] = -np.inf
    return topk_mean(s, k)


def _tokens(s: str) -> list[str]:
    return [w for w in s.lower().translate(_PUNCT).split() if w not in _STOP]


def token_f1(a: str, b: str) -> float:
    """Bag-of-words F1 between two short answers (lower-cased, punctuation and stop words removed)."""
    x, y = _tokens(a), _tokens(b)
    if not x or not y:
        return float(x == y)
    common = sum(min(x.count(w), y.count(w)) for w in set(x))
    if common == 0:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


def answer_support(answer: str, neighbour_answers: Sequence[str], weights: Sequence[float]) -> float:
    """Weighted agreement in [0, 1] between a generated answer and the answers of retrieved cases.

    Yes/no answers agree when the first word matches; other answers use :func:`token_f1`.
    """
    w = np.asarray(weights, dtype=np.float64)
    if len(neighbour_answers) != w.size or w.size == 0:
        raise ValueError("need one weight per neighbour answer and at least one neighbour")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")

    def yn(s: str) -> str | None:
        t = _tokens(s) or s.lower().split()
        return t[0] if t and t[0] in {"yes", "no"} else None

    a_yn = yn(answer)
    agree = []
    for b in neighbour_answers:
        b_yn = yn(b)
        if a_yn is not None or b_yn is not None:
            agree.append(float(a_yn == b_yn))
        else:
            agree.append(token_f1(answer, b))
    return float(np.dot(w, agree) / w.sum())


@dataclass
class CaseMemory:
    """Image embeddings plus the labelled turns attached to each image.

    ``cases[i]`` is the list of turns (dicts with at least ``question`` and ``answer``) of memory image i.
    """
    emb: np.ndarray
    image_ids: list[str]
    cases: list[list[dict]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.emb = _normalise_rows(self.emb)
        if len(self.image_ids) != self.emb.shape[0]:
            raise ValueError("one image id per embedding row")
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("image ids must be unique")
        if not self.cases:
            self.cases = [[] for _ in self.image_ids]
        if len(self.cases) != len(self.image_ids):
            raise ValueError("one case list per image")

    def __len__(self) -> int:
        return len(self.image_ids)

    def add(self, emb: np.ndarray, image_ids: Sequence[str], cases: Sequence[list[dict]]) -> "CaseMemory":
        """Return a new memory with extra images (e.g. expert-labelled cases of a new disease)."""
        return CaseMemory(np.vstack([self.emb, _normalise_rows(emb)]), self.image_ids + list(image_ids),
                          self.cases + [list(c) for c in cases])

    def subset(self, keep: Sequence[bool]) -> "CaseMemory":
        m = np.asarray(keep, dtype=bool)
        if m.shape != (len(self),):
            raise ValueError("keep mask must have one entry per memory image")
        idx = np.where(m)[0]
        return CaseMemory(self.emb[idx], [self.image_ids[i] for i in idx], [self.cases[i] for i in idx])

    def similarities(self, query: np.ndarray, exclude_ids: Sequence[set[str]] | None = None) -> np.ndarray:
        """Cosine similarities (queries x memory images); excluded ids per query get -inf."""
        q = _normalise_rows(np.atleast_2d(query))
        s = (q @ self.emb.T).astype(np.float64)
        if exclude_ids is not None:
            pos = {iid: j for j, iid in enumerate(self.image_ids)}
            for r, ex in enumerate(exclude_ids):
                for iid in ex:
                    if iid in pos:
                        s[r, pos[iid]] = -np.inf
        return s

    def familiarity(self, query: np.ndarray, k: int = 1, exclude_ids: Sequence[set[str]] | None = None) -> np.ndarray:
        return topk_mean(self.similarities(query, exclude_ids), k)

    def nearest(self, query: np.ndarray, k: int, exclude_ids: Sequence[set[str]] | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """Indices and similarities of the k most similar memory images per query (descending)."""
        s = self.similarities(query, exclude_ids)
        k = min(k, s.shape[1])
        idx = np.argsort(-s, axis=1, kind="stable")[:, :k]
        return idx, np.take_along_axis(s, idx, axis=1)
