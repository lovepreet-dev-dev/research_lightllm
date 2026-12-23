"""Shared helpers of the conference-paper experiments: paths, files, scoring rows and photo-cluster intervals.

Every job runs from ~/agrivlm (scripts/hpc wrappers). New files go to cache/conf, ckpt/conf and outputs/conf there;
archived results (outputs/f14, outputs/f14e) are only read.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGRI = Path(os.environ.get("AGRIVLM", "~/agrivlm")).expanduser()
DATA = Path("~/data/agri_llava").expanduser()
CACHE, OUT, OLD = AGRI / "cache/conf", AGRI / "outputs/conf", AGRI / "outputs/f14"
FOLDS, SEEDS = range(5), range(3)
DRAWS, BOOT_SEED = 10_000, 20261223


# ---------------------------------------------------------------- files and modules
def load_module(name: str, path: Path):
    """Import a script of agrivlm/future (the folder names start with digits, so a normal import cannot)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def candidates_module():
    return load_module("candx_candidates", AGRI / "future/14_candx/candidates.py")


def explore_module():
    return load_module("f13_explore", AGRI / "future/13_monitor/explore.py")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def by_key(rows: list[dict], key: str) -> dict:
    out = {r[key]: r for r in rows}
    if not rows or len(out) != len(rows):
        raise ValueError(f"missing or duplicate {key}")
    return out


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", str(text).lower()))


# ---------------------------------------------------------------- statistics
def cluster_interval(values, clusters: list, level: float = 0.95, draws: int = DRAWS) -> list[float]:
    """Percentile interval of the mean when whole clusters (photos, categories, inquiries) are resampled."""
    names, index = np.unique(np.asarray(clusters), return_inverse=True)
    total = np.bincount(index, weights=np.asarray(values, float))
    count = np.bincount(index).astype(float)
    pick = np.random.default_rng(BOOT_SEED).integers(len(names), size=(draws, len(names)))
    means = total[pick].sum(1) / count[pick].sum(1)
    tail = 100 * (1 - level) / 2
    return [float(x) for x in np.percentile(means, [tail, 100 - tail])]


def summary(rows: list[dict], a: str = "before", b: str = "after") -> dict:
    """Mean of b - a in points with photo- and category-cluster intervals, and transitions of 0/1 outcomes."""
    x, y = (np.array([r[k] for r in rows], float) for k in (a, b))
    d = 100 * (y - x)
    photos, cats = [r["image"] for r in rows], [r["category"] for r in rows]
    out = {"n": len(rows), "photos": len(set(photos)), "before": round(100 * x.mean(), 2),
           "after": round(100 * y.mean(), 2), "delta": round(d.mean(), 2),
           "photo_ci95": np.round(cluster_interval(d, photos), 2).tolist(),
           "photo_ci90": np.round(cluster_interval(d, photos, 0.90), 2).tolist(),
           "category_ci95": np.round(cluster_interval(d, cats), 2).tolist()}
    if set(np.unique(np.concatenate([x, y]))) <= {0.0, 1.0}:
        out.update(prior_correct=int(x.sum()), lost=int(((x == 1) & (y == 0)).sum()),
                   repaired=int(((x == 0) & (y == 1)).sum()))
    return out


def case_key(r: dict) -> tuple:
    return r["fold"], r["seed"], r["image"], r["question"], r["metric"]


def pair_rows(a: list[dict], b: list[dict], field_a: str = "score", field_b: str = "score") -> list[dict]:
    """Join two score lists case by case; both must cover exactly the same cases."""
    x, y = {case_key(r): r for r in a}, {case_key(r): r for r in b}
    if len(x) != len(a) or len(y) != len(b) or x.keys() != y.keys():
        raise ValueError(f"unmatched cases: {len(a)} vs {len(b)}, common {len(x.keys() & y.keys())}")
    return [{**x[k], "before": x[k][field_a], "after": y[k][field_b]} for k in x]


def group(rows: list[dict], field: str) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return dict(out)
