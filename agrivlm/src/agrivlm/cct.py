"""Counterfactual case training (CCT, plan 13).

A retrieval-augmented student (RAFT) can answer a training question about a known pest or disease either from
its weights or from the reference cases in its prompt. On training categories the two agree, so nothing teaches
it to prefer the cases. A new category is the opposite situation: its name exists only in the cases.

CCT creates that situation during training. For a training turn whose reference cases include a case of its own
category, the category's names are replaced -- in the question, the answer and the lines of the same-category
cases, consistently -- by a fictitious name drawn afresh each time the turn is used. The image is unchanged. The
right name can then only be read from the cases, so the student learns to take names (and facts about them) from
its case memory. Applied with probability ``p`` per eligible turn and epoch; other turns are ordinary RAFT turns.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Iterable, Sequence

# identification questions ("What is the name of the insect in the picture?", "What disease is causing ...")
ID_RE = re.compile(r"(name of|scientific name|what (disease|diseases|insect|insects|pest|pests)\b|name the organism|"
                   r"is the insect in the picture called|what is the insect in the picture\?|may be the cause)", re.I)
_SYL = ("ba", "ce", "da", "fo", "gu", "hi", "ka", "lo", "mu", "na", "pe", "ri", "sa", "to", "vu", "xe", "zo",
        "bel", "cor", "dan", "fen", "gor", "lim", "mor", "nis", "pol", "rax", "sel", "tor", "vin")
MIN_NAME_CHARS = 6


def pseudo_name(rng: random.Random) -> str:
    """A fictitious two-word name such as 'Kamorvu selti' (not a real pest or disease name)."""
    genus = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3))).capitalize()
    species = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3)))
    return f"{genus} {species}"


def category_names(pairs: Iterable[dict]) -> dict[str, list[str]]:
    """Names of every category, longest first: the category id as words (with and without its crop word) and
    the short answers given to its identification questions. Names shorter than MIN_NAME_CHARS are dropped."""
    names: dict[str, set[str]] = defaultdict(set)
    for p in pairs:
        c = p.get("category", "instruct")
        if c == "instruct":
            continue
        words = c.replace("_", " ").strip()
        names[c].add(words)
        parts = words.split(" ", 1)
        if len(parts) == 2:
            names[c].add(parts[1])
        a = p["answer"].strip().rstrip(".")
        if ID_RE.search(p["question"]) and 0 < len(a.split()) <= 6 and a.lower() not in {"yes", "no"}:
            names[c].add(a)
    return {c: sorted({n for n in v if len(n) >= MIN_NAME_CHARS}, key=lambda n: (-len(n), n.lower()))
            for c, v in names.items()}


def _pattern(names: Sequence[str]) -> re.Pattern | None:
    if not names:
        return None
    alt = "|".join(re.escape(n) for n in names)          # longest first: the regex tries alternatives in order
    return re.compile(rf"(?<![A-Za-z])(?:{alt})(?![A-Za-z])", re.I)


def mentions(text: str, names: Sequence[str]) -> bool:
    pat = _pattern(names)
    return bool(pat and pat.search(text))


def substitute(text: str, names: Sequence[str], new: str) -> str:
    """Replace every mention of any of ``names`` (case-insensitive, whole words) by ``new``."""
    pat = _pattern(names)
    return pat.sub(new, text) if pat else text


def cct_prompt(question: str, answer: str, context: str, same_lines: Sequence[int], names: Sequence[str],
               new: str) -> tuple[str, str]:
    """Counterfactual (prompt, answer): names replaced in the question, the answer and the context lines
    ``same_lines`` (the reference cases of the turn's own category). Returns the full prompt text
    (context + newline + question, the RAFT format) and the new answer."""
    lines = context.split("\n")
    for i in same_lines:
        lines[i] = substitute(lines[i], names, new)
    return "\n".join(lines) + "\n" + substitute(question, names, new), substitute(answer, names, new)


def eligible(question: str, answer: str, context: str, same_lines: Sequence[int], names: Sequence[str]) -> bool:
    """A turn qualifies when its question or answer names its category and a same-category case does too."""
    if not same_lines or not mentions(question + "\n" + answer, names):
        return False
    lines = context.split("\n")
    return any(mentions(lines[i], names) for i in same_lines if 0 <= i < len(lines))


def candx_names(names: Sequence[str], candidates: Sequence[dict], category: str) -> list[str]:
    """Plan 14 (CanDx) renaming list of a turn's category: its CCT names plus the canonical name shown in its
    candidate line, longest first (the substitution regex tries alternatives in order)."""
    out = set(names)
    out.update(c["name"] for c in candidates if c["category"] == category and c.get("name"))
    return sorted(out, key=lambda n: (-len(n), n.lower()))
