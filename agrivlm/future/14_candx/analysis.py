"""Plan 14 (CanDx, paper 4) analysis (cpuq): every number, table and figure of the paper, from prediction files.

Sections (each skipped with a printed note when its inputs are missing, so partial results can be inspected):
  A  image-level diagnosis accuracy (correct = max official F1 >= 0.5 against the gold names of the item's category)
     per model x context x memory, by role, per fold and pooled; memory top-1 name; candidate recall@1/@5; the
     retrained reference; paired bootstrap tests (10k, image level, seed 0)
  B  VQA-Bench official closed accuracy / open F1: `full` setting (3 seeds) and novel/seen-category test questions
  C  conformal differential: split-conformal LAC sets on the candidate pool (guarantee and validity check on seen
     categories only, over random calibration splits; coverage on novel images is measured, not guaranteed; set size, actions, wrong direct answers) vs sampling-only and
     memory-only pools
  C2 Addendum A (README): open-world differential with a NONE option, calibrated on held-out categories of the
     same fold (category-level splits; one image per category = finite-sample valid, 1/n weights = approximate)
  C3 Addendum B (README), POST HOC / exploratory: candidate re-ranking (student log-prob, memory top-1, cross-fitted
     conditional logit) and the learned scores in the section-C and Addendum-A procedures
  D  tab_diagnosis.tex, tab_openworld.tex, tab_rerank.tex, tab_vqa.tex, tab_differential.tex, fig_coverage.pdf, fig_memory.pdf, summary.json and
     numbers.tex (every macro of MACROS.md; `n/a` when an input is missing)

Environment: F14_IN (root holding outputs/f14 and cache/f14; default .), F14_WRITE (output folder; default
<F14_IN>/outputs/f14), F14_DATA (Agri-LLaVA root with vqa/agri_llava_vqa_test_{question.jsonl,answer.json};
default ~/data/agri_llava), F14_SPLITS (random calibration splits; default 1000).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from paper_numbers import N_BOOT, RNG_SEED, fmt_p, paired_p  # noqa: E402

from agrivlm.cct import ID_RE, mentions  # noqa: E402
from agrivlm.data import load_vqa_bench  # noqa: E402
from agrivlm.eval.agri_vqa import load_predictions, score_official  # noqa: E402
from agrivlm.monitor.differential import (ACTIONS, Item, OWArrays, category_splits, conditional_logit_probs,  # noqa: E402
                                          dedupe, evaluate, fit_conditional_logit, fit_logistic, is_correct,
                                          lac_quantile, max_f1, memory_pool, name_f1, open_world_item,
                                          predict_logistic, sampling_pool, student_pool)

IN = Path(os.environ.get("F14_IN", "."))
O = IN / "outputs/f14"
C = IN / "cache/f14"
W = Path(os.environ.get("F14_WRITE", O))
DATA = Path(os.environ.get("F14_DATA", "~/data/agri_llava")).expanduser()
N_SPLITS = int(os.environ.get("F14_SPLITS", 1000))
ALPHAS = (0.1, 0.2)
VIOL_MARGIN = 0.05
MATCH = 0.5
FOLD_MEMS = ("full", "photo1", "seen")
NOTES: list[str] = []


def note(msg: str) -> None:
    NOTES.append(msg)
    print(f"  [skip] {msg}")


def jl(path):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def pct(x):
    return None if x is None else 100.0 * float(x)


def boot_ci(d: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(RNG_SEED)
    b = d[rng.integers(0, d.size, (N_BOOT, d.size))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ----------------------------------------------------------------------------------------------- data
class Dx:
    def __init__(self):
        fj = O / "folds.json"
        self.folds = json.loads(fj.read_text())["folds"] if fj.exists() else []
        if not self.folds:
            note(f"{fj} missing: no fold settings")
        nj = C / "names.json"
        nm = json.loads(nj.read_text()) if nj.exists() else {"gold": {}, "canonical": {}}
        if not nj.exists():
            note(f"{nj} missing: gold names fall back to the category id as words")
        self.gold, self.canon = nm.get("gold", {}), nm.get("canonical", {})
        self.fold_settings = [f"fold{i}" for i in range(len(self.folds))]
        self.items = {}
        for s in ["full"] + self.fold_settings:
            rows = jl(C / f"items_{s}.jsonl")
            if rows is None:
                note(f"items_{s}.jsonl missing")
                continue
            self.items[s] = {r["item_id"]: r for r in rows}
        self.folds_present = [s for s in self.fold_settings if s in self.items]
        self._runs, self._ctx = {}, {}

    def golds(self, cat):
        g = self.gold.get(cat) or []
        return g if g else [cat.replace("_", " ")]

    def ids(self, s, role):
        it = self.items.get(s, {})
        if role == "test":
            return [i for i, r in it.items() if r.get("split") == "test" and r.get("role") != "cal"]
        if role == "novel_test":
            return [i for i, r in it.items() if r.get("role") == "novel" and r.get("split") == "test"]
        return [i for i, r in it.items() if r.get("role") == role]

    def runs(self, s, model, ctx):
        """Per-seed {item_id: max F1} for <model>_s<k>_items_<ctx>.jsonl."""
        key = (s, model, ctx)
        if key not in self._runs:
            out = []
            for f in sorted((O / s).glob(f"{model}_s[0-9]_items_{ctx}.jsonl")):
                cat = {i: r["category"] for i, r in self.items.get(s, {}).items()}
                d = {}
                for p in jl(f):
                    if p["item_id"] in cat:
                        d[p["item_id"]] = max_f1(p.get("answer", ""), self.golds(cat[p["item_id"]]))
                out.append(d)
            self._runs[key] = out
        return self._runs[key]

    def ctx(self, s, mem, kind="candx", what="items"):
        key = (s, mem, kind, what)
        if key not in self._ctx:
            rows = jl(C / "ctx" / f"{what}_{s}_{mem}_{kind}.jsonl")
            idk = "item_id" if what == "items" else "question_id"
            self._ctx[key] = None if rows is None else {r[idk]: r for r in rows}
        return self._ctx[key]

    def vals(self, s, spec):
        """{item_id: (correct in [0, 1] (seed mean), max F1 (seed mean))} for one method spec."""
        kind = spec[0]
        if kind == "m":
            runs = self.runs(s, spec[1], spec[2])
            if not runs:
                return {}
            common = set(runs[0]).intersection(*runs[1:]) if len(runs) > 1 else set(runs[0])
            return {i: (float(np.mean([r[i] >= MATCH for r in runs])), float(np.mean([r[i] for r in runs])))
                    for i in common}
        ctx = self.ctx(s, spec[1])
        if ctx is None:
            return {}
        out = {}
        for i, r in self.items.get(s, {}).items():
            if i not in ctx:
                continue
            cands = ctx[i].get("candidates") or []
            if kind == "top":
                f = max_f1(cands[0]["name"], self.golds(r["category"])) if cands else 0.0
                out[i] = (float(f >= MATCH), f)
            elif kind == "rec":
                hit = float(any(c.get("category") == r["category"] for c in cands[:spec[2]]))
                out[i] = (hit, hit)
        return out


def fill(spec, mem):
    return tuple(x.replace("{m}", mem) if isinstance(x, str) else x for x in spec)


METHODS = [
    ("SFT", ("m", "sft", "none")),
    ("SFT + raw cases", ("m", "sft", "{m}_raw")),
    ("SFT + candidates", ("m", "sft", "{m}_candx")),
    ("Memory top-1", ("top", "{m}")),
    ("CanDx rho=0", ("m", "candx0", "{m}_candx")),
    ("CanDx", ("m", "candx", "{m}_candx")),
    ("CanDx, no context", ("m", "candx", "none")),
    ("RAFT", ("m", "raft", "{m}_raw")),
    ("Recall@1", ("rec", "{m}", 1)),
    ("Recall@5", ("rec", "{m}", 5)),
]
SPEC = dict(METHODS)


def collect(D, spec, role, settings):
    """Concatenate one method's per-item values over settings for a role; None if nothing is available."""
    keys, c, f, per = [], [], [], {}
    for s in settings:
        v = D.vals(s, spec)
        ids = [i for i in D.ids(s, role) if i in v]
        if not ids:
            continue
        keys += [(s, i) for i in ids]
        c += [v[i][0] for i in ids]
        f += [v[i][1] for i in ids]
        per[s] = 100 * float(np.mean([v[i][0] for i in ids]))
    if not keys:
        return None
    return {"keys": keys, "c": np.array(c), "f": np.array(f), "per": per}


def stats(col):
    if col is None:
        return None
    return {"acc": 100 * float(col["c"].mean()), "meanF1": 100 * float(col["f"].mean()), "n": len(col["keys"]),
            "per_fold": col["per"]}


def paired(colA, colB):
    if colA is None or colB is None:
        return None
    b = dict(zip(colB["keys"], colB["c"]))
    keys = [k for k in colA["keys"] if k in b]
    if not keys:
        return None
    a_ = dict(zip(colA["keys"], colA["c"]))
    x, y = np.array([a_[k] for k in keys]), np.array([b[k] for k in keys])
    lo, hi = boot_ci(100 * (x - y))
    return {"n": len(keys), "a": 100 * float(x.mean()), "b": 100 * float(y.mean()),
            "diff": 100 * float((x - y).mean()), "ci": [lo, hi], "p": paired_p(x, y)}


# -------------------------------------------------------------------------------------- A: diagnosis
def section_a(D):
    print("\n== A. image-level diagnosis accuracy ==")
    A = {"folds": {}, "full": {}, "tests": {}, "retrained": None}
    F = D.folds_present
    if F:
        for mem in FOLD_MEMS:
            A["folds"][mem] = {}
            for role in ("novel", "seen", "cal"):
                A["folds"][mem][role] = {lab: st for lab, sp in METHODS
                                         if (st := stats(collect(D, fill(sp, mem), role, F))) is not None}
        tests = [("primary", "CanDx", "SFT + raw cases"), ("rename", "CanDx", "CanDx rho=0"),
                 ("top", "CanDx", "Memory top-1"), ("cand", "CanDx", "SFT + candidates"),
                 ("raw_vs_sft", "SFT + raw cases", "SFT")]
        for mem in FOLD_MEMS:
            for role in ("novel", "seen"):
                for name, a, b in tests:
                    r = paired(collect(D, fill(SPEC[a], mem), role, F), collect(D, fill(SPEC[b], mem), role, F))
                    if r:
                        A["tests"][f"{role}_{mem}_{name}"] = {"a": a, "b": b, **r}
                r = paired(collect(D, fill(SPEC["CanDx"], mem), role, F), collect(D, SPEC["SFT"], role, F))
                if r:
                    A["tests"][f"{role}_{mem}_vs_sft_noctx"] = {"a": "CanDx", "b": "SFT (no context)", **r}
    else:
        note("A folds: no fold items")
    if "full" in D.items:
        for role in ("test", "cal"):
            A["full"][role] = {}
            for lab, sp in METHODS:
                sp = fill(sp, "all")
                st = stats(collect(D, sp, role, ["full"]))
                if st is None:
                    continue
                if sp[0] == "m":
                    ids = D.ids("full", role)
                    st["acc_seeds"] = [100 * float(np.mean([r[i] >= MATCH for i in ids if i in r]))
                                       for r in D.runs("full", sp[1], sp[2]) if any(i in r for i in ids)]
                    st["seeds"] = len(st["acc_seeds"])
                A["full"][role][lab] = st
        for name, a, b in [("full_vs_sft", "CanDx", "SFT"), ("full_vs_top", "CanDx", "Memory top-1"),
                           ("full_vs_raw", "CanDx", "SFT + raw cases")]:
            r = paired(collect(D, fill(SPEC[a], "all"), "test", ["full"]), collect(D, fill(SPEC[b], "all"), "test", ["full"]))
            if r:
                A["tests"][name] = {"a": a, "b": b, **r}
        # retrained reference: full-setting SFT (all categories, no context) on test images of held-out categories
        if F:
            ret = D.vals("full", SPEC["SFT"])
            cdx = collect(D, fill(SPEC["CanDx"], "full"), "novel_test", F)
            if ret and cdx is not None:
                keys = [k for k in cdx["keys"] if k[1] in ret]
                if keys:
                    cm = dict(zip(cdx["keys"], cdx["c"]))
                    x = np.array([cm[k] for k in keys])
                    y = np.array([ret[k[1]][0] for k in keys])
                    A["retrained"] = {"n": len(keys), "retrained_sft": 100 * float(y.mean()),
                                      "candx": 100 * float(x.mean()), "diff": 100 * float((x - y).mean()),
                                      "p": paired_p(x, y)}
    else:
        note("A full: items_full.jsonl missing")
    # print
    for mem, roles in A["folds"].items():
        for role, d in roles.items():
            if d:
                print(f"  folds, memory {mem:<6} {role:<5} " +
                      "  ".join(f"{k} {v['acc']:.1f} (n {v['n']})" for k, v in d.items()))
    for role, d in A["full"].items():
        if d:
            print(f"  full setting {role:<5} " + "  ".join(f"{k} {v['acc']:.1f}" for k, v in d.items()))
    for k, t in A["tests"].items():
        print(f"  test {k:<28} {t['diff']:+.1f} pts [{t['ci'][0]:+.1f}, {t['ci'][1]:+.1f}] p {fmt_p(t['p'])} (n {t['n']}; {t['a']} vs {t['b']})")
    if A["retrained"]:
        r = A["retrained"]
        print(f"  retrained reference (novel test images, n {r['n']}): full SFT {r['retrained_sft']:.1f}  "
              f"CanDx {r['candx']:.1f}  p {fmt_p(r['p'])}")
    return A


# ------------------------------------------------------------------------------------------- B: VQA
VQA_METHODS = [("SFT", "sft", "none"), ("SFT + raw cases", "sft", "{m}_raw"), ("SFT + candidates", "sft", "{m}_candx"),
               ("CanDx rho=0", "candx0", "{m}_candx"), ("CanDx", "candx", "{m}_candx"),
               ("CanDx, no context", "candx", "none"), ("RAFT", "raft", "{m}_raw")]


def section_b(D):
    print("\n== B. VQA-Bench official scores ==")
    qf, af = DATA / "vqa/agri_llava_vqa_test_question.jsonl", DATA / "vqa/agri_llava_vqa_test_answer.json"
    B = {"full": {}, "folds": {}, "tests": {}, "n_id_questions": None, "name_in_context": None}
    if not (qf.exists() and af.exists()):
        note(f"B: VQA ground truth not found under {DATA}")
        return B, None, {}
    gt = load_vqa_bench(qf, af)
    closed = np.array([g["answer_type"] == "CLOSED" for g in gt])
    cats = np.array([g["category"] for g in gt])
    B["n_id_questions"] = int(sum(g["answer_type"] == "OPEN" and bool(ID_RE.search(g["question"])) for g in gt))
    B["n_questions"] = len(gt)

    def score(f):
        m = {p["question_id"]: p for p in load_predictions(f)}
        try:
            pred = [m[g["question_id"]] for g in gt]
        except KeyError:
            note(f"B: {f} does not cover every test question")
            return None
        return np.array([i["score"] for i in score_official(gt, pred)[1]])

    def runs(s, model, ctx):
        out = [score(f) for f in sorted((O / s).glob(f"{model}_s[0-9]_vqa_{ctx}.jsonl"))]
        return [r for r in out if r is not None]

    allr = {}
    for lab, model, ctx in VQA_METHODS:
        rs = runs("full", model, ctx.replace("{m}", "all"))
        if rs:
            allr[lab] = rs
            c = [100 * r[closed].mean() for r in rs]
            o = [100 * r[~closed].mean() for r in rs]
            B["full"][lab] = {"closed": float(np.mean(c)), "open": float(np.mean(o)), "closed_seeds": c, "open_seeds": o,
                              "closed_sd": float(np.std(c, ddof=1)) if len(c) > 1 else None,
                              "open_sd": float(np.std(o, ddof=1)) if len(o) > 1 else None, "seeds": len(rs)}
    if not B["full"]:
        note("B full: no VQA prediction files")
    for a, b in (("CanDx", "SFT"), ("CanDx", "SFT + raw cases"), ("SFT + raw cases", "SFT")):
        if a in allr and b in allr:
            x, y = np.mean(allr[a], 0), np.mean(allr[b], 0)
            B["tests"][f"full: {a} vs {b}"] = {
                "closed_diff": 100 * float((x - y)[closed].mean()), "closed_p": paired_p(x[closed], y[closed]),
                "open_diff": 100 * float((x - y)[~closed].mean()), "open_p": paired_p(x[~closed], y[~closed])}
    # folds: per-question scores pooled (novel: each question once; seen: once per fold where it is seen)
    F = D.folds_present or [f"fold{i}" for i in range(len(D.folds))]
    fold_scores = {}
    for lab, model, ctx in VQA_METHODS:
        for grp, gmem in (("novel", "full"), ("seen", "full"), ("seen_seenmem", "seen")):
            sc, cl, keys = [], [], []
            for s in F:
                rs = runs(s, model, ctx.replace("{m}", gmem))
                if not rs:
                    continue
                held = set(D.folds[int(s[4:])])
                m = np.isin(cats, list(held)) if grp == "novel" else ~np.isin(cats, list(held))
                sc.append(np.mean(rs, 0)[m])
                cl.append(closed[m])
                keys += [(s, j) for j in np.where(m)[0]]
            if sc:
                sc, cl = np.concatenate(sc), np.concatenate(cl)
                fold_scores[(lab, grp)] = (keys, sc, cl)
                B["folds"].setdefault(grp, {})[lab] = {"closed": 100 * float(sc[cl].mean()) if cl.any() else None,
                                                       "open": 100 * float(sc[~cl].mean()) if (~cl).any() else None,
                                                       "n": int(sc.size), "folds": len({k[0] for k in keys})}
    if not B["folds"]:
        note("B folds: no VQA prediction files")
    for a, b in (("CanDx", "SFT"), ("CanDx", "SFT + raw cases")):
        if (a, "novel") in fold_scores and (b, "novel") in fold_scores:
            ka, xa, ca = fold_scores[(a, "novel")]
            kb, xb, _ = fold_scores[(b, "novel")]
            mb = dict(zip(kb, xb))
            sel = [i for i, k in enumerate(ka) if k in mb]
            x, y, cl = xa[sel], np.array([mb[ka[i]] for i in sel]), ca[sel]
            B["tests"][f"folds novel: {a} vs {b}"] = {
                "closed_diff": 100 * float((x - y)[cl].mean()), "closed_p": paired_p(x[cl], y[cl]),
                "open_diff": 100 * float((x - y)[~cl].mean()), "open_p": paired_p(x[~cl], y[~cl])}
    # share of novel-category test questions whose raw-case context names their category (full memory)
    hit = tot = 0
    for s in F:
        ctx = D.ctx(s, "full", "raw", "vqa")
        if ctx is None:
            continue
        held = set(D.folds[int(s[4:])])
        for g in gt:
            if g["category"] in held and g["question_id"] in ctx:
                names = sorted(set(D.golds(g["category"]) + [D.canon.get(g["category"], "")]) - {""}, key=len, reverse=True)
                hit += mentions(ctx[g["question_id"]].get("context", ""), names)
                tot += 1
    B["name_in_context"] = 100 * hit / tot if tot else None
    for lab, v in B["full"].items():
        print(f"  full {lab:<20} closed {v['closed']:.1f}  open {v['open']:.1f}  ({v['seeds']} seeds)")
    for grp, d in B["folds"].items():
        for lab, v in d.items():
            print(f"  folds {grp:<5} {lab:<20} closed {v['closed'] if v['closed'] is None else round(v['closed'], 1)}  "
                  f"open {v['open'] if v['open'] is None else round(v['open'], 1)}  (n {v['n']})")
    for k, t in B["tests"].items():
        print(f"  test {k}: closed {t['closed_diff']:+.1f} p {fmt_p(t['closed_p'])}; open {t['open_diff']:+.1f} p {fmt_p(t['open_p'])}")
    if B["name_in_context"] is not None:
        print(f"  raw-case context names the category for {B['name_in_context']:.1f}% of novel-category test questions")
    return B, gt, {"gt": gt, "closed": closed, "fold_scores": fold_scores, "allr": allr}


def section_b2(D, B, ctx):
    """Paper extras on the pooled novel-category test questions of the folds: retrained reference, question types,
    memory top-1 on identification questions, POST HOC hybrid, and the rho = 0 comparison."""
    print("\n== B2. VQA extras on novel-category test questions (folds pooled) ==")
    X = {}
    if not ctx:
        note("B2: no VQA ground truth")
        return X
    gt, closed, fs, allr = ctx["gt"], ctx["closed"], ctx["fold_scores"], ctx["allr"]
    is_id = np.array([g["answer_type"] == "OPEN" and bool(ID_RE.search(g["question"])) for g in gt])

    def nov(lab):
        if (lab, "novel") not in fs:
            return None
        keys, sc, _ = fs[(lab, "novel")]
        return dict(zip(keys, sc))

    def score_of(d, keys, mask):
        sel = [k for k in keys if mask[k[1]]]
        return 100 * float(np.mean([d[k] for k in sel])) if sel and d is not None else None

    def pair(da, db, mask):
        if da is None or db is None:
            return None
        keys = [k for k in da if k in db and mask[k[1]]]
        if not keys:
            return None
        x, y = np.array([da[k] for k in keys]), np.array([db[k] for k in keys])
        return {"n": len(keys), "a": 100 * float(x.mean()), "b": 100 * float(y.mean()),
                "diff": 100 * float((x - y).mean()), "p": paired_p(x, y)}

    cdx, raw, cdx0 = nov("CanDx"), nov("SFT + raw cases"), nov("CanDx rho=0")
    # (2) retrained reference: full-setting SFT (no context, mean of seeds) on the same pooled questions
    if cdx is not None and "SFT" in allr:
        ret_q = np.mean(allr["SFT"], 0)
        ret = {k: float(ret_q[k[1]]) for k in cdx}
        X["retrained"] = {"closed": score_of(ret, list(ret), closed), "open": score_of(ret, list(ret), ~closed),
                          "seeds": len(allr["SFT"]), "vs_candx_open": pair(cdx, ret, ~closed)}
    # (3) question types (OPEN only) and the memory top-1 answer on identification questions
    top = {}
    for s in D.folds_present or [f"fold{i}" for i in range(len(D.folds))]:
        c = D.ctx(s, "full", "candx", "vqa")
        if c is None:
            continue
        held = set(D.folds[int(s[4:])])
        for j, g in enumerate(gt):
            if g["category"] in held and g["question_id"] in c:
                cands = c[g["question_id"]].get("candidates") or []
                top[(s, j)] = name_f1(cands[0]["name"], g["answer"]) if cands else 0.0
    top = top or None
    other = ~closed & ~is_id
    X["types"] = {"id_n": int(is_id.sum()), "SFT + raw cases": {"id": score_of(raw, list(raw or {}), is_id),
                                                                  "other": score_of(raw, list(raw or {}), other)},
                  "CanDx": {"id": score_of(cdx, list(cdx or {}), is_id), "other": score_of(cdx, list(cdx or {}), other)},
                  "Memory top-1": {"id": score_of(top, list(top or {}), is_id)}}
    # (4) POST HOC hybrid: memory top-1 name on identification questions, CanDx elsewhere
    if cdx is not None and top is not None:
        hyb = {k: (top[k] if is_id[k[1]] and k in top else v) for k, v in cdx.items()}
        X["hybrid_post_hoc"] = {"open": score_of(hyb, list(hyb), ~closed), "vs_candx_open": pair(hyb, cdx, ~closed)}
    # (5) rho = 0 vs CanDx on the questions where both exist
    if cdx0 is not None and cdx is not None:
        t = pair(cdx0, cdx, ~closed)
        X["rename"] = t and {"candx0_open": t["a"], "candx_open_same": t["b"], "p": t["p"], "n": t["n"], "diff": -t["diff"]}
    for k, v in X.items():
        print(f"  {k}: {json.dumps(jsonable(v))[:400]}")
    return X


# -------------------------------------------------------------------------------- C: differential
def pool_items(D, s, kind, mem):
    """{item_id: Item} for one pool kind in one setting, or None if the input file is missing."""
    rows, it = None, D.items.get(s, {})
    out = {}
    if kind in ("CanDx", "SFT + candidates"):
        model = "candx_s0" if kind == "CanDx" else "sft_s0"
        rows = jl(O / s / f"{model}_cand_{mem}.jsonl")
        if rows is None:
            return None
        for r in rows:
            if r["item_id"] in it:
                names, p, _ = student_pool(r["pool"])
                out[r["item_id"]] = Item.from_pool(names, p, D.golds(it[r["item_id"]]["category"]))
    elif kind == "Sampling (SFT)":
        rows = jl(O / s / "sft_s0_samples_none.jsonl") or jl(O / s / f"sft_s0_samples_{mem}.jsonl")
        if rows is None:
            return None
        for r in rows:
            if r["item_id"] in it:
                names, p = sampling_pool(r["samples"])
                out[r["item_id"]] = Item.from_pool(names, p, D.golds(it[r["item_id"]]["category"]))
    elif kind == "Memory only":
        ctx = D.ctx(s, mem)
        if ctx is None:
            return None
        for i, r in ctx.items():
            if i in it:
                names, p = memory_pool(r.get("candidates") or [])
                out[i] = Item.from_pool(names, p, D.golds(it[i]["category"]))
    return out


def wavg(results, key):
    n = sum(r["n"] for r in results if r.get("n"))
    return sum(r[key] * r["n"] for r in results if r.get("n")) / n if n else None


def pooled_eval(per_fold, keys=("coverage", "truth_in_set", "set_size", "wrong_answer") + tuple(f"share_{a}" for a in ACTIONS)):
    per_fold = [r for r in per_fold if r.get("n")]
    if not per_fold:
        return None
    return {"n": sum(r["n"] for r in per_fold), **{k: wavg(per_fold, k) for k in keys},
            "qhat": [r.get("qhat") for r in per_fold]}


def validity(groups, alpha, n_splits, seed=RNG_SEED):
    """groups: per fold, list of Items (cal ∪ seen). Each split halves every fold's pool at random; returns the
    pooled-over-folds coverage per split, per-fold-split coverage, and mean set size on the evaluation halves."""
    rng = np.random.default_rng(seed)
    sc = [np.array([it.score for it in g]) for g in groups]
    lens = [np.array([it.probs.size for it in g]) for g in groups]
    mats = []
    for g in groups:
        k = max([it.probs.size for it in g] + [1])
        P = np.full((len(g), k), -1.0)          # padding: 1 - (-1) = 2 > any finite threshold
        for j, it in enumerate(g):
            P[j, :it.probs.size] = it.probs
        mats.append(P)
    pooled_cov, fold_cov, sizes = [], [], []
    for _ in range(n_splits):
        hit = tot = sz = 0
        for s, P, ln in zip(sc, mats, lens):
            perm = rng.permutation(s.size)
            h = s.size // 2
            ci, ei = perm[:h], perm[h:]
            q = lac_quantile(s[ci], alpha)
            cov = s[ei] <= q
            fold_cov.append(float(cov.mean()))
            hit += int(cov.sum())
            tot += ei.size
            sz += int(ln[ei].sum()) if math.isinf(q) else int(((1.0 - P[ei]) <= q + 1e-12).sum())
        pooled_cov.append(hit / tot)
        sizes.append(sz / tot)
    pooled_cov, fold_cov = np.array(pooled_cov), np.array(fold_cov)
    thr = 1 - alpha - VIOL_MARGIN
    return {"coverage": float(pooled_cov.mean()), "coverage_sd": float(pooled_cov.std()),
            "violation_share": float((pooled_cov < thr).mean()),
            "violation_share_per_fold": float((fold_cov < thr).mean()),
            "fold_coverage": float(fold_cov.mean()), "set_size": float(np.mean(sizes)), "n_splits": n_splits,
            "n_pool": int(sum(s.size for s in sc))}


POOLS = ("CanDx", "SFT + candidates", "Sampling (SFT)", "Memory only")


def section_c(D, n_splits=N_SPLITS, alphas=ALPHAS):
    print("\n== C. conformal differential (split-conformal LAC; guaranteed on seen categories, measured on novel) ==")
    Cr = {"folds": {}, "full": {}, "reach": {}}
    for mem in FOLD_MEMS:
        for kind in POOLS:
            per = {}
            for s in D.folds_present:
                its = pool_items(D, s, kind, mem)
                if its is None:
                    continue
                per[s] = {role: [its[i] for i in D.ids(s, role) if i in its] for role in ("cal", "seen", "novel")}
            if not per:
                continue
            res = {}
            for role in ("cal", "seen", "novel"):
                allit = [x for v in per.values() for x in v[role]]
                if allit:
                    Cr["reach"].setdefault(mem, {}).setdefault(kind, {})[role] = 100 * float(np.mean([np.isfinite(x.score) for x in allit]))
            for alpha in alphas:
                r = {}
                dep_seen, dep_nov, dep_all, shift = [], [], [], []
                for s, g in per.items():
                    if not g["cal"]:
                        continue
                    q = lac_quantile([x.score for x in g["cal"]], alpha)
                    dep_seen.append({"qhat": q, **evaluate(g["seen"], q)})
                    dep_nov.append({"qhat": q, **evaluate(g["novel"], q)})
                    dep_all.append({"qhat": q, **evaluate(g["seen"] + g["novel"], q)})
                    qs = lac_quantile([x.score for x in g["cal"] + g["seen"]], alpha)
                    shift.append({"qhat": qs, **evaluate(g["novel"], qs)})
                r["deployed_seen"] = pooled_eval(dep_seen)
                r["deployed_novel"] = pooled_eval(dep_nov)
                r["deployed_all"] = pooled_eval(dep_all)
                r["shift_novel"] = pooled_eval(shift)
                groups = [g["cal"] + g["seen"] for g in per.values() if len(g["cal"] + g["seen"]) >= 4]
                r["validity_seen"] = validity(groups, alpha, n_splits) if groups else None
                res[str(alpha)] = r
            Cr["folds"].setdefault(mem, {})[kind] = res
    if not Cr["folds"]:
        note("C folds: no candidate-pool files")
    # full setting (summary only): calibrate on val images, evaluate on the test images
    for kind in POOLS:
        its = pool_items(D, "full", kind, "all") if "full" in D.items else None
        if not its:
            continue
        cal = [its[i] for i in D.ids("full", "cal") if i in its]
        te = [its[i] for i in D.ids("full", "test") if i in its]
        if not cal or not te:
            continue
        Cr["full"][kind] = {str(a): {"deployed_test": {"qhat": (q := lac_quantile([x.score for x in cal], a)), **evaluate(te, q)},
                                     "validity": validity([cal + te], a, n_splits)} for a in alphas}
    for mem, d in Cr["folds"].items():
        for kind, res in d.items():
            for a, r in res.items():
                v, sh, dep = r["validity_seen"], r["shift_novel"], r["deployed_all"]
                if v is None or sh is None or dep is None:
                    continue
                print(f"  {mem:<6} {kind:<17} a={a}: seen cov {100 * v['coverage']:.1f} (viol {100 * v['violation_share']:.1f}%, "
                      f"size {v['set_size']:.2f})  novel cov (measured) {100 * sh['coverage']:.1f}, truth in set {100 * sh['truth_in_set']:.1f} (size {sh['set_size']:.2f})  "
                      f"answer/diff/esc {100 * dep['share_answer']:.0f}/{100 * dep['share_differential']:.0f}/"
                      f"{100 * dep['share_escalate']:.0f}%  wrong answers {100 * dep['wrong_answer']:.1f}%")
    return Cr


# ------------------------------------------------------------------- C2: Addendum A, open-world differential
def ow_raw(D, s, kind, mem):
    """{item_id: (names, p_student, correct, top memory similarity)} for the novel images of one fold, or None."""
    model = "candx_s0" if kind == "CanDx" else "sft_s0"
    rows, ctx, it = jl(O / s / f"{model}_cand_{mem}.jsonl"), D.ctx(s, mem), D.items.get(s, {})
    if rows is None or ctx is None:
        return None
    out = {}
    for r in rows:
        i = r["item_id"]
        if i not in it or it[i].get("role") != "novel" or i not in ctx:
            continue
        names, p, _ = student_pool(r["pool"])
        golds = D.golds(it[i]["category"])
        cands = ctx[i].get("candidates") or []
        out[i] = (names, p, np.array([is_correct(n, golds) for n in names], bool),
                  float(cands[0]["sim"]) if cands else 0.0)
    return out


def _mean_eval(evals):
    ev = [e for e in evals if e.get("n")]
    keys = ("coverage", "truth_in_set", "set_size", "share_answer", "share_differential", "share_escalate", "wrong_answer")
    return {k: float(np.mean([e[k] for e in ev])) for k in keys} if ev else None


def open_world(D, raw, n_splits=N_SPLITS, alphas=ALPHAS):
    """Addendum-A procedure on {fold: {item_id: (names, p, correct, top memory similarity)}} (novel images):
    p(NONE) by a logistic model fitted on the other folds, then 1,000 category splits per fold."""
    if len(raw) < 2:
        return None
    feats = {s: (np.array([[v[3], v[1].max() if v[1].size else 0.0] for v in r.values()]),
                 np.array([not v[2].any() for v in r.values()], float)) for s, r in raw.items()}
    per = {"subsample": {a: [] for a in alphas}, "weighted": {a: [] for a in alphas}}
    fits = {}
    for s, r in raw.items():
        X = np.concatenate([feats[t][0] for t in raw if t != s])
        y = np.concatenate([feats[t][1] for t in raw if t != s])
        beta = fit_logistic(X, y)
        fits[s] = {"beta": beta.tolist(), "n_fit": int(y.size), "none_rate_fit": float(y.mean()),
                   "none_rate_fold": float(feats[s][1].mean())}
        pn = predict_logistic(beta, feats[s][0])
        ids = list(r)
        items = [open_world_item(r[i][0], r[i][1], r[i][2], pn[j]) for j, i in enumerate(ids)]
        groups = [D.items[s][i]["category"] for i in ids]
        if len(set(groups)) < 2:
            continue
        res = category_splits(OWArrays(items), groups, alphas, n_splits, seed=RNG_SEED + int(s[4:]))
        for m in res:
            for a in alphas:
                per[m][a].append(res[m][a])
    if not any(per["subsample"][alphas[0]]):
        return None
    out = {"fits": fits}
    for m in per:
        for a in alphas:
            flat = [e for fold in per[m][a] for e in fold if e.get("n")]
            cov = np.array([e["coverage"] for e in flat])
            # coverage pooled over folds within one split (the same split index in every fold)
            pc = [sum(f[b]["coverage"] * f[b]["n"] for f in per[m][a] if f[b].get("n")) /
                  max(1, sum(f[b]["n"] for f in per[m][a] if f[b].get("n"))) for b in range(n_splits)]
            thr = 1 - a - VIOL_MARGIN
            out.setdefault(m, {})[str(a)] = {**_mean_eval(flat), "violation_share": float((cov < thr).mean()),
                                             "violation_share_pooled": float((np.array(pc) < thr).mean()),
                                             "coverage_pooled": float(np.mean(pc)), "n_fold_splits": len(flat)}
    return out


def print_ow(prefix, out, alphas=ALPHAS):
    for m in ("subsample", "weighted"):
        for a in alphas:
            v = out[m][str(a)]
            print(f"  {prefix} {m:<9} a={a}: cov {100 * v['coverage']:.1f} (viol {100 * v['violation_share']:.1f}%)  "
                  f"truth in set {100 * v['truth_in_set']:.1f}  size {v['set_size']:.2f}  answer/diff/esc "
                  f"{100 * v['share_answer']:.0f}/{100 * v['share_differential']:.0f}/{100 * v['share_escalate']:.0f}%  "
                  f"wrong {100 * v['wrong_answer']:.1f}%")


def section_c2(D, n_splits=N_SPLITS, alphas=ALPHAS):
    print("\n== C2. Addendum A: open-world differential (NONE option, calibrated on held-out categories) ==")
    R = {}
    for mem in ("full", "photo1"):
        for kind in ("CanDx", "SFT + candidates"):
            raw = {s: r for s in D.folds_present if (r := ow_raw(D, s, kind, mem))}
            out = open_world(D, raw, n_splits, alphas)
            if out is None:
                continue
            R.setdefault(mem, {})[kind] = out
            print_ow(f"{mem:<6} {kind:<17}", out, alphas)
    if not R:
        note("C2: no candidate-pool files for the folds")
    return R


# ------------------------------------------------------------- C3: Addendum B (POST HOC) re-ranking + learned scores
def rr_raw(D, s, kind, mem):
    """Per item (all roles): pool names after dedupe, features [sim, sim - top sim, rank, mean log-prob, greedy match],
    correctness, memory flags; None if inputs are missing."""
    model = "candx_s0" if kind == "CanDx" else "sft_s0"
    rows, ctx, it = jl(O / s / f"{model}_cand_{mem}.jsonl"), D.ctx(s, mem), D.items.get(s, {})
    if rows is None or ctx is None:
        return None
    out = {}
    for r in rows:
        i = r["item_id"]
        if i not in it or i not in ctx:
            continue
        cands = ctx[i].get("candidates") or []
        sims = [float(c["sim"]) for c in cands] or [0.0]
        top, low = max(sims), min(sims)
        by_cat = {c.get("category"): (k + 1, float(c["sim"])) for k, c in enumerate(cands)}
        pool = r["pool"]
        names_all = [str(e["name"]) for e in pool]
        keep = dedupe(names_all)                         # memory entries come first: a matching greedy answer merges
        greedy = next((str(e["name"]) for e in pool if e.get("source") == "greedy"), None)
        golds = D.golds(it[i]["category"])
        X, ok, is_mem, names = [], [], [], []
        n_mem = 0
        for j in keep:
            e = pool[j]
            if e.get("source") == "memory":
                rank, sim = by_cat.get(e.get("category"), (n_mem + 1, sims[min(n_mem, len(sims) - 1)]))
                n_mem += 1
            else:
                rank, sim = 6, low
            lp = float(e["sum_logprob"]) / max(1, int(e["n_tokens"]))
            gm = float(greedy is not None and max(name_f1(greedy, e["name"]), name_f1(e["name"], greedy)) >= MATCH)
            X.append([sim, sim - top, rank, lp, gm])
            ok.append(is_correct(e["name"], golds))
            is_mem.append(e.get("source") == "memory")
            names.append(str(e["name"]))
        if not X:
            continue
        out[i] = {"names": names, "X": np.array(X), "correct": np.array(ok, bool), "mem": np.array(is_mem, bool),
                  "role": it[i].get("role"), "top": top}
    return out


def seen_calibrated(per, alphas=ALPHAS, n_splits=N_SPLITS):
    """Section-C procedure on {fold: {role: [Item]}}: calibrate on cal, evaluate on seen / novel; validity splits of
    cal ∪ seen; shift (cal ∪ seen -> novel)."""
    res = {}
    for alpha in alphas:
        dep_seen, dep_nov, dep_all, shift = [], [], [], []
        for g in per.values():
            if not g["cal"]:
                continue
            q = lac_quantile([x.score for x in g["cal"]], alpha)
            dep_seen.append({"qhat": q, **evaluate(g["seen"], q)})
            dep_nov.append({"qhat": q, **evaluate(g["novel"], q)})
            dep_all.append({"qhat": q, **evaluate(g["seen"] + g["novel"], q)})
            qs = lac_quantile([x.score for x in g["cal"] + g["seen"]], alpha)
            shift.append({"qhat": qs, **evaluate(g["novel"], qs)})
        groups = [g["cal"] + g["seen"] for g in per.values() if len(g["cal"] + g["seen"]) >= 4]
        res[str(alpha)] = {"deployed_seen": pooled_eval(dep_seen), "deployed_novel": pooled_eval(dep_nov),
                           "deployed_all": pooled_eval(dep_all), "shift_novel": pooled_eval(shift),
                           "validity_seen": validity(groups, alpha, n_splits) if groups else None}
    return res


def section_c3(D, n_splits=N_SPLITS, alphas=ALPHAS):
    print("\n== C3. Addendum B -- POST HOC (exploratory): candidate re-ranking and learned scores ==")
    R = {"rerank": {}, "tests": {}, "seen_calibrated": {}, "open_world": {}, "weights": {}}
    for mem in ("full", "photo1"):
        for kind in ("CanDx", "SFT + candidates"):
            raw = {s: r for s in D.folds_present if (r := rr_raw(D, s, kind, mem))}
            if len(raw) < 2:
                continue
            learned, weights = {}, {}
            for s in raw:
                Xs = [v["X"] for t in raw if t != s for v in raw[t].values() if v["role"] == "novel"]
                Cs = [v["correct"] for t in raw if t != s for v in raw[t].values() if v["role"] == "novel"]
                w = fit_conditional_logit(Xs, Cs)
                weights[s] = w.tolist()
                learned[s] = {i: conditional_logit_probs(w, v["X"]) for i, v in raw[s].items()}
            R["weights"].setdefault(mem, {})[kind] = {"features": ["sim", "sim - top sim", "rank", "mean log-prob",
                                                                    "greedy match"], "per_fold": weights}
            # (1) top-1 accuracy of each selection rule
            chosen = {"student (constrained)": {}, "memory top-1": {}, "learned": {}}
            for s, r in raw.items():
                for i, v in r.items():
                    lp = np.where(v["mem"], v["X"][:, 3], -np.inf)
                    a = int(np.argmax(lp)) if v["mem"].any() else int(np.argmax(v["X"][:, 3]))
                    b = int(np.argmin(v["X"][:, 2]))
                    c = int(np.argmax(learned[s][i]))
                    for lab, j in (("student (constrained)", a), ("memory top-1", b), ("learned", c)):
                        chosen[lab][(s, i)] = float(v["correct"][j])
            for role in ("novel", "seen"):
                cols = {}
                for lab, d in chosen.items():
                    keys = [k for k in d if raw[k[0]][k[1]]["role"] == role]
                    if keys:
                        cols[lab] = {"keys": keys, "c": np.array([d[k] for k in keys]), "f": np.array([d[k] for k in keys]), "per": {}}
                free = collect(D, ("m", "candx" if kind == "CanDx" else "sft", f"{mem}_candx"), role, list(raw))
                if free is not None:
                    cols["free text"] = free
                R["rerank"].setdefault(mem, {}).setdefault(kind, {})[role] = {lab: stats(col) for lab, col in cols.items()}
                for a_, b_ in (("learned", "memory top-1"), ("learned", "free text"), ("student (constrained)", "memory top-1"),
                               ("student (constrained)", "free text")):
                    t = paired(cols.get(a_), cols.get(b_))
                    if t:
                        R["tests"][f"{role}_{mem}_{kind}: {a_} vs {b_}"] = {"a": a_, "b": b_, **t}
                print(f"  POST HOC {mem:<6} {kind:<17} {role:<5} top-1: " +
                      "  ".join(f"{lab} {100 * col['c'].mean():.1f}" for lab, col in cols.items()) + f"  (n {len(next(iter(cols.values()))['keys'])})")
            # (2) learned probabilities in the conformal procedures
            per = {s: {role: [Item(raw[s][i]["names"], learned[s][i], raw[s][i]["correct"]) for i in D.ids(s, role) if i in raw[s]]
                       for role in ("cal", "seen", "novel")} for s in raw}
            sc = seen_calibrated(per, alphas, n_splits)
            R["seen_calibrated"].setdefault(mem, {})[kind] = sc
            for a in alphas:
                v, dn = sc[str(a)]["validity_seen"], sc[str(a)]["deployed_novel"]
                if v and dn:
                    print(f"  POST HOC {mem:<6} {kind:<17} seen-calibrated a={a}: seen cov {100 * v['coverage']:.1f} (viol "
                          f"{100 * v['violation_share']:.1f}%)  novel cov (measured) {100 * dn['coverage']:.1f}, truth in set "
                          f"{100 * dn['truth_in_set']:.1f}, size {dn['set_size']:.2f}, answer/diff/esc {100 * dn['share_answer']:.0f}/"
                          f"{100 * dn['share_differential']:.0f}/{100 * dn['share_escalate']:.0f}%, wrong {100 * dn['wrong_answer']:.1f}%")
            owr = {s: {i: (raw[s][i]["names"], learned[s][i], raw[s][i]["correct"], raw[s][i]["top"])
                       for i in raw[s] if raw[s][i]["role"] == "novel"} for s in raw}
            ow = open_world(D, owr, n_splits, alphas)
            if ow is not None:
                R["open_world"].setdefault(mem, {})[kind] = ow
                print_ow(f"POST HOC {mem:<6} {kind:<17} open-world", ow, alphas)
    for k, t in R["tests"].items():
        print(f"  POST HOC test {k}: {t['diff']:+.1f} pts p {fmt_p(t['p'])} (n {t['n']})")
    if not R["rerank"]:
        note("C3: no candidate-pool files for the folds")
    return R


def write_rerank_table(R3):
    p = lambda x: f1d(None if x is None else 100 * x)  # noqa: E731
    rows = []
    for mem in ("full", "photo1"):
        for kind in ("CanDx", "SFT + candidates"):
            for role in ("novel", "seen"):
                d = get(R3, "rerank", mem, kind, role) or {}
                t = lambda a, b: get(R3, "tests", f"{role}_{mem}_{kind}: {a} vs {b}", "p")  # noqa: E731
                pt = t("learned", "memory top-1")
                rows.append([mem, kind, role] + [f1d(get(d, lab, "acc")) for lab in
                                                 ("free text", "student (constrained)", "memory top-1", "learned")]
                            + ["n/a" if pt is None else fmt_p(pt)])
    lines = ["% POST HOC (Addendum B, exploratory): top-1 diagnosis accuracy (%) of each selection rule, folds pooled",
             r"\begin{tabular}{lllrrrrr}", r"\toprule",
             r"Memory & Pool & Images & Free text & Student (constrained) & Memory top-1 & Learned (post hoc) & $p$ learned vs top-1 \\",
             r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}", ""]
    rows = []
    for mem in ("full", "photo1"):
        for kind in ("CanDx", "SFT + candidates"):
            for a in ALPHAS:
                sc = get(R3, "seen_calibrated", mem, kind, str(a)) or {}
                dn = sc.get("deployed_novel") or {}
                rows.append([mem, kind, "seen-calibrated", f"{a}", p(dn.get("coverage")), "--", p(dn.get("truth_in_set")),
                             f1d(dn.get("set_size"), 2), p(dn.get("share_answer")), p(dn.get("share_differential")),
                             p(dn.get("share_escalate")), p(dn.get("wrong_answer"))])
                for m in ("subsample", "weighted"):
                    v = get(R3, "open_world", mem, kind, m, str(a)) or {}
                    rows.append([mem, kind, f"open-world, {m}", f"{a}", p(v.get("coverage")), p(v.get("violation_share")),
                                 p(v.get("truth_in_set")), f1d(v.get("set_size"), 2), p(v.get("share_answer")),
                                 p(v.get("share_differential")), p(v.get("share_escalate")), p(v.get("wrong_answer"))])
    lines += ["% POST HOC: conformal differential with the learned scores, novel images (coverage measured for seen-calibrated)",
              r"\begin{tabular}{llllrrrrrrrr}", r"\toprule",
              r"Memory & Pool & Calibration & $\alpha$ & Coverage & Viol. & Truth in set & Size & Answer & Diff. & Escalate & Wrong ans. \\",
              r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    (W / "tab_rerank.tex").write_text("\n".join(lines) + "\n")


def write_openworld_table(R):
    rows = []
    p = lambda x: f1d(None if x is None else 100 * x)  # noqa: E731
    for mem in ("full", "photo1"):
        for kind in ("CanDx", "SFT + candidates"):
            for m, lab in (("subsample", "one image per category"), ("weighted", "weighted (approx.)")):
                for a in ALPHAS:
                    v = get(R, mem, kind, m, str(a))
                    if v is None:
                        rows.append([mem, kind, lab, f"{a}"] + ["n/a"] * 8)
                        continue
                    rows.append([mem, kind, lab, f"{a}", p(v["coverage"]), p(v["violation_share"]), p(v["truth_in_set"]),
                                 f1d(v["set_size"], 2), p(v["share_answer"]), p(v["share_differential"]),
                                 p(v["share_escalate"]), p(v["wrong_answer"])])
    tex_table(W / "tab_openworld.tex",
              ["Memory", "Pool", "Calibration", r"$\alpha$", "Coverage", "Viol.", "Truth in set", "Size", "Answer", "Diff.",
               "Escalate", "Wrong ans."], rows, "llllrrrrrrrr",
              "Addendum A: open-world differential (NONE option) on novel images, calibrated on other held-out categories "
              "of the same fold; mean over folds x 1,000 category splits; percentages except set size")


# ------------------------------------------------------------------------------------- D: outputs
def f1d(x, nd=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return None
        d = d[k]
    return d


def tex_table(path, header, rows, colspec, caption_note=""):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "mid" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption_note:
        lines.insert(0, f"% {caption_note}")
    path.write_text("\n".join(lines) + "\n")


def write_tables(A, B, Cr):
    W.mkdir(parents=True, exist_ok=True)
    labs = ["SFT", "SFT + raw cases", "SFT + candidates", "Memory top-1", "CanDx rho=0", "CanDx"]
    show = {"CanDx rho=0": r"CanDx ($\rho=0$)", "CanDx": r"CanDx ($\rho=0.5$)", "Recall@5": "True category in the 5 candidates"}
    rows = []
    for lab in labs + ["mid", "Recall@5"]:
        if lab == "mid":
            rows.append("mid")
            continue
        r = [show.get(lab, lab)]
        for mem, role in (("full", "novel"), ("photo1", "novel"), ("seen", "novel"), ("seen", "seen")):
            r.append(f1d(get(A, "folds", mem, role, lab, "acc")))
        r.append(f1d(get(A, "full", "test", lab, "acc")))
        rows.append(r)
    tex_table(W / "tab_diagnosis.tex",
              ["Method", "Novel, full mem.", "Novel, one photo", "Novel, seen mem.", "Seen images", "All categories"],
              rows, "lrrrrr", "image-level diagnosis accuracy (%); folds pooled; last column = full setting, mean of seeds")
    rows = []
    for lab in ["SFT", "SFT + raw cases", "SFT + candidates", "CanDx rho=0", "CanDx"]:
        fu = get(B, "full", lab) or {}

        def ms(k):
            v, sd = fu.get(k), fu.get(k + "_sd")
            return "n/a" if v is None else (f"{v:.1f}" + (f" $\\pm$ {sd:.1f}" if sd is not None else ""))
        rows.append([show.get(lab, lab), ms("closed"), ms("open"),
                     f1d(get(B, "folds", "novel", lab, "closed")), f1d(get(B, "folds", "novel", lab, "open")),
                     f1d(get(B, "folds", "seen", lab, "closed")), f1d(get(B, "folds", "seen", lab, "open"))])
    tex_table(W / "tab_vqa.tex", ["Method", "Closed", "Open F1", "Novel closed", "Novel open F1", "Seen closed", "Seen open F1"],
              rows, "lrrrrrr", "VQA-Bench official scores; first two columns full setting (mean +- sd over seeds)")
    rows = []
    for kind in POOLS:
        for a in ALPHAS:
            r = get(Cr, "folds", "full", kind, str(a))
            if r is None:
                rows.append([kind, f"{a}"] + ["n/a"] * 9)
                continue
            v, sh, dep = r.get("validity_seen") or {}, r.get("shift_novel") or {}, r.get("deployed_all") or {}
            p = lambda x: f1d(None if x is None else 100 * x)  # noqa: E731
            rows.append([kind, f"{a}", p(v.get("coverage")), p(v.get("violation_share")), p(sh.get("coverage")),
                         f1d(v.get("set_size"), 2), f1d(sh.get("set_size"), 2), p(dep.get("share_answer")),
                         p(dep.get("share_differential")), p(dep.get("share_escalate")), p(dep.get("wrong_answer"))])
    tex_table(W / "tab_differential.tex",
              ["Pool", r"$\alpha$", "Cov. seen", "Viol.", "Cov. novel (measured)", "Size seen", "Size novel", "Answer", "Diff.",
               "Escalate", "Wrong ans."], rows, "llrrrrrrrrr",
              "conformal differential, full memory, folds pooled; percentages except set sizes; coverage is guaranteed only for seen categories (novel: measured)")


def write_figures(D, A):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        note(f"figures: matplotlib unavailable ({e})")
        return []
    made = []
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8})
    # coverage vs alpha (full memory): seen (guaranteed; mean over splits) and novel (measured under shift)
    grid = np.round(np.arange(0.05, 0.31, 0.05), 2)
    curves = {}
    for kind in ("CanDx", "Memory only", "Sampling (SFT)"):
        per = {}
        for s in D.folds_present:
            its = pool_items(D, s, kind, "full")
            if its:
                per[s] = {role: [its[i] for i in D.ids(s, role) if i in its] for role in ("cal", "seen", "novel")}
        if not per:
            continue
        seen_c, nov_c = [], []
        for a in grid:
            groups = [g["cal"] + g["seen"] for g in per.values() if len(g["cal"] + g["seen"]) >= 4]
            seen_c.append(validity(groups, a, min(200, N_SPLITS))["coverage"] if groups else np.nan)
            sh = pooled_eval([{"qhat": (q := lac_quantile([x.score for x in g["cal"] + g["seen"]], a)), **evaluate(g["novel"], q)}
                              for g in per.values()])
            nov_c.append(sh["coverage"] if sh else np.nan)
        curves[kind] = (seen_c, nov_c)
    if curves:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        ax.plot(grid, 1 - grid, color="black", lw=0.8, ls=":", label="target $1-\\alpha$")
        sty = {"CanDx": "tab:blue", "Memory only": "tab:orange", "Sampling (SFT)": "tab:green"}
        for kind, (sc, nc) in curves.items():
            ax.plot(grid, sc, color=sty[kind], marker="o", ms=3, lw=1, label=f"{kind}, seen")
            ax.plot(grid, nc, color=sty[kind], marker="s", ms=3, lw=1, ls="--", label=f"{kind}, novel (measured)")
        ax.set_xlabel("target miscoverage $\\alpha$")
        ax.set_ylabel("empirical coverage")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(W / "fig_coverage.pdf")
        plt.close(fig)
        made.append("fig_coverage.pdf")
    # accuracy on novel images by memory
    labs = ["SFT + raw cases", "Memory top-1", "SFT + candidates", "CanDx"]
    mems = [m for m in ("seen", "photo1", "full") if get(A, "folds", m, "novel")]
    if mems:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        w = 0.8 / len(labs)
        for j, lab in enumerate(labs):
            ys = [get(A, "folds", m, "novel", lab, "acc") for m in mems]
            ax.bar(np.arange(len(mems)) + (j - (len(labs) - 1) / 2) * w, [np.nan if y is None else y for y in ys],
                   w, label=lab)
        sft = get(A, "folds", "full", "novel", "SFT", "acc")
        if sft is not None:
            ax.axhline(sft, color="black", lw=0.8, ls=":", label="SFT, no context")
        ax.set_xticks(range(len(mems)))
        ax.set_xticklabels({"seen": "no photo of\nnew disease", "photo1": "one photo", "full": "all photos"}[m] for m in mems)
        ax.set_ylabel("diagnosis accuracy, novel images (%)")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(W / "fig_memory.pdf")
        plt.close(fig)
        made.append("fig_memory.pdf")
    return made


MACRO_NAMES = """dxNovSFT dxNovSFTraw dxNovSFTcand dxNovTop dxNovCanDx dxNovCanDxZero dxNovRetrained dxNovCanDxTest dxNovOracle
dxPhotoSFTraw dxPhotoTop dxPhotoCanDx dxNovSeenSFT dxNovSeenCanDx dxSeenSFT dxSeenSFTraw dxSeenTop dxSeenCanDx
dxFullSFT dxFullTop dxFullCanDx recTopOneNov recTopFiveNov recTopOneSeen recTopFiveSeen
dPrimary pPrimary dRename pRename dTop pTop dCand pCand dSeen pSeen
vqaClosedSFT vqaOpenSFT vqaClosedSFTraw vqaOpenSFTraw vqaClosedCanDx vqaOpenCanDx pVqaClosed pVqaOpen
vqaNovOpenSFT vqaNovOpenSFTraw vqaNovOpenCanDx vqaNovClosedSFT vqaNovClosedCanDx
covSeen covSeenB covViol covNovel covNovelB setSeen setNovel shareAnswer shareDiff shareEsc harmAnswer
covSampling setSampling covMemory setMemory ciSeen truthNovel truthNovelB
nNovelImages nSeenImages nCalImages nCategories nFolds nIdQuestions nameInContext cpuPlain cpuCandx
owCov owCovB owCovPooled owViol owSet owAnswer owDiff owEsc owHarm owTruth owEscSeenCal
rrStudent rrTop rrLearned rrLearnedSeen pLearnedTop lbCov lbSet lbAnswer lbDiff lbEsc lbHarm lbTruth lbCovA lbEscA
lsCov lsEsc
pVqaNovOpen pVqaNovOpenSFT pVqaNovClosed vqaSeenOpenSFT vqaSeenClosedSFT vqaSeenOpenCanDx vqaSeenClosedCanDx
nRename dRenameSeen pRenameSeen dxPhotoP pLearnedFree setNovelB shareAnswerB shareDiffB shareEscB harmAnswerB
owViolB owTruthB owSetB owAnswerB owDiffB owEscB owHarmB lbViolA lbTruthA lbSetA lbAnswerA lbDiffA lbHarmA lbViol
vqaNovOpenSFTcand vqaNovClosedSFTcand vqaNovOpenRetrained vqaNovClosedRetrained pRetrained dRetrained
vqaNovIdSFTraw vqaNovIdCanDx vqaNovIdTop vqaNovOtherSFTraw vqaNovOtherCanDx vqaNovOpenHybrid pHybrid
vqaNovOpenCanDxZero vqaNovOpenCanDxSub pVqaRename""".split()


def cpu_seconds():
    """CPU seconds per answer (4 threads) from bench_latency.py outputs, if measured: outputs/f14/cpu_plain.json and
    outputs/f14/cpu_candx.json (key latency_mean_s)."""
    out = {}
    for k in ("plain", "candx"):
        f = O / f"cpu_{k}.json"
        out[k] = json.loads(f.read_text()).get("latency_mean_s") if f.exists() else None
    return out


def macros(D, A, B, Cr, R=None, R3=None, B2=None):
    m = {}
    acc = lambda mem, role, lab: f1d(get(A, "folds", mem, role, lab, "acc"))  # noqa: E731
    m.update(dxNovSFT=acc("full", "novel", "SFT"), dxNovSFTraw=acc("full", "novel", "SFT + raw cases"),
             dxNovSFTcand=acc("full", "novel", "SFT + candidates"), dxNovTop=acc("full", "novel", "Memory top-1"),
             dxNovCanDx=acc("full", "novel", "CanDx"), dxNovCanDxZero=acc("full", "novel", "CanDx rho=0"),
             dxNovRetrained=f1d(get(A, "retrained", "retrained_sft")), dxNovCanDxTest=f1d(get(A, "retrained", "candx")),
             dxNovOracle=acc("full", "novel", "Recall@5"),
             dxPhotoSFTraw=acc("photo1", "novel", "SFT + raw cases"), dxPhotoTop=acc("photo1", "novel", "Memory top-1"),
             dxPhotoCanDx=acc("photo1", "novel", "CanDx"),
             dxNovSeenSFT=acc("seen", "novel", "SFT + raw cases"), dxNovSeenCanDx=acc("seen", "novel", "CanDx"),
             dxSeenSFT=acc("seen", "seen", "SFT"), dxSeenSFTraw=acc("seen", "seen", "SFT + raw cases"),
             dxSeenTop=acc("seen", "seen", "Memory top-1"), dxSeenCanDx=acc("seen", "seen", "CanDx"),
             dxFullSFT=f1d(get(A, "full", "test", "SFT", "acc")), dxFullTop=f1d(get(A, "full", "test", "Memory top-1", "acc")),
             dxFullCanDx=f1d(get(A, "full", "test", "CanDx", "acc")),
             recTopOneNov=acc("full", "novel", "Recall@1"), recTopFiveNov=acc("full", "novel", "Recall@5"),
             recTopOneSeen=acc("seen", "seen", "Recall@1"), recTopFiveSeen=acc("seen", "seen", "Recall@5"))
    for mac, key in (("Primary", "novel_full_primary"), ("Rename", "novel_full_rename"), ("Top", "novel_full_top"),
                     ("Cand", "novel_full_cand"), ("Seen", "seen_seen_vs_sft_noctx")):
        t = get(A, "tests", key)
        m["d" + mac] = f1d(get(t, "diff"))
        m["p" + mac] = "n/a" if t is None else fmt_p(t["p"])
    ci = get(A, "tests", "seen_seen_vs_sft_noctx", "ci")
    m["ciSeen"] = "n/a" if ci is None else f"[{ci[0]:.1f}, {ci[1]:.1f}]"
    m.update(vqaClosedSFT=f1d(get(B, "full", "SFT", "closed")), vqaOpenSFT=f1d(get(B, "full", "SFT", "open")),
             vqaClosedSFTraw=f1d(get(B, "full", "SFT + raw cases", "closed")),
             vqaOpenSFTraw=f1d(get(B, "full", "SFT + raw cases", "open")),
             vqaClosedCanDx=f1d(get(B, "full", "CanDx", "closed")), vqaOpenCanDx=f1d(get(B, "full", "CanDx", "open")))
    t = get(B, "tests", "full: CanDx vs SFT")
    m["pVqaClosed"] = "n/a" if t is None else fmt_p(t["closed_p"])
    m["pVqaOpen"] = "n/a" if t is None else fmt_p(t["open_p"])
    m.update(vqaNovOpenSFT=f1d(get(B, "folds", "novel", "SFT", "open")),
             vqaNovOpenSFTraw=f1d(get(B, "folds", "novel", "SFT + raw cases", "open")),
             vqaNovOpenCanDx=f1d(get(B, "folds", "novel", "CanDx", "open")),
             vqaNovClosedSFT=f1d(get(B, "folds", "novel", "SFT", "closed")),
             vqaNovClosedCanDx=f1d(get(B, "folds", "novel", "CanDx", "closed")))
    P = lambda *path: f1d(None if get(Cr, "folds", "full", *path) is None else 100 * get(Cr, "folds", "full", *path))  # noqa: E731
    m.update(covSeen=P("CanDx", "0.1", "validity_seen", "coverage"), covSeenB=P("CanDx", "0.2", "validity_seen", "coverage"),
             covViol=P("CanDx", "0.1", "validity_seen", "violation_share"),
             covNovel=P("CanDx", "0.1", "shift_novel", "coverage"), covNovelB=P("CanDx", "0.2", "shift_novel", "coverage"),
             setSeen=f1d(get(Cr, "folds", "full", "CanDx", "0.1", "validity_seen", "set_size"), 2),
             setNovel=f1d(get(Cr, "folds", "full", "CanDx", "0.1", "shift_novel", "set_size"), 2),
             shareAnswer=P("CanDx", "0.1", "deployed_all", "share_answer"),
             shareDiff=P("CanDx", "0.1", "deployed_all", "share_differential"),
             shareEsc=P("CanDx", "0.1", "deployed_all", "share_escalate"),
             harmAnswer=P("CanDx", "0.1", "deployed_all", "wrong_answer"),
             covSampling=P("Sampling (SFT)", "0.1", "shift_novel", "coverage"),
             setSampling=f1d(get(Cr, "folds", "full", "Sampling (SFT)", "0.1", "shift_novel", "set_size"), 2),
             covMemory=P("Memory only", "0.1", "shift_novel", "coverage"),
             truthNovel=P("CanDx", "0.1", "shift_novel", "truth_in_set"),
             truthNovelB=P("CanDx", "0.2", "shift_novel", "truth_in_set"),
             setMemory=f1d(get(Cr, "folds", "full", "Memory only", "0.1", "shift_novel", "set_size"), 2))
    cnt = lambda role: str(sum(len(D.ids(s, role)) for s in D.folds_present)) if D.folds_present else "n/a"  # noqa: E731
    cats = {c for f in D.folds for c in f}
    cpu = cpu_seconds()
    m.update(nNovelImages=cnt("novel"), nSeenImages=cnt("seen"), nCalImages=cnt("cal"),
             nCategories=str(len(cats)) if cats else "n/a", nFolds=str(len(D.folds)) if D.folds else "n/a",
             nIdQuestions="n/a" if B.get("n_id_questions") is None else str(B["n_id_questions"]),
             nameInContext=f1d(B.get("name_in_context")), cpuPlain=f1d(cpu["plain"], 2), cpuCandx=f1d(cpu["candx"], 2))
    ow = lambda a, key, meth="subsample": get(R or {}, "full", "CanDx", meth, a, key)  # noqa: E731
    pw = lambda x: f1d(None if x is None else 100 * x)  # noqa: E731
    m.update(owCov=pw(ow("0.1", "coverage")), owCovB=pw(ow("0.2", "coverage")),
             owCovPooled=pw(ow("0.1", "coverage", "weighted")), owViol=pw(ow("0.1", "violation_share")),
             owSet=f1d(ow("0.1", "set_size"), 2), owAnswer=pw(ow("0.1", "share_answer")),
             owDiff=pw(ow("0.1", "share_differential")), owEsc=pw(ow("0.1", "share_escalate")),
             owHarm=pw(ow("0.1", "wrong_answer")), owTruth=pw(ow("0.1", "truth_in_set")),
             owEscSeenCal=P("CanDx", "0.1", "deployed_novel", "share_escalate"))
    rr = lambda role, lab: f1d(get(R3 or {}, "rerank", "full", "CanDx", role, lab, "acc"))  # noqa: E731
    tl = get(R3 or {}, "tests", "novel_full_CanDx: learned vs memory top-1")
    lb = lambda a, key: pw(get(R3 or {}, "open_world", "full", "CanDx", "subsample", a, key))  # noqa: E731
    ls = lambda key: pw(get(R3 or {}, "seen_calibrated", "full", "CanDx", "0.2", "deployed_novel", key))  # noqa: E731
    m.update(rrStudent=rr("novel", "student (constrained)"), rrTop=rr("novel", "memory top-1"), rrLearned=rr("novel", "learned"),
             rrLearnedSeen=rr("seen", "learned"), pLearnedTop="n/a" if tl is None else fmt_p(tl["p"]),
             lbCov=lb("0.2", "coverage"), lbSet=f1d(get(R3 or {}, "open_world", "full", "CanDx", "subsample", "0.2", "set_size"), 2),
             lbAnswer=lb("0.2", "share_answer"), lbDiff=lb("0.2", "share_differential"), lbEsc=lb("0.2", "share_escalate"),
             lbHarm=lb("0.2", "wrong_answer"), lbTruth=lb("0.2", "truth_in_set"),
             lbCovA=lb("0.1", "coverage"), lbEscA=lb("0.1", "share_escalate"),
             lsCov=ls("coverage"), lsEsc=ls("share_escalate"))
    X = B2 or {}
    fp = lambda t: "n/a" if t is None else fmt_p(t["p"])  # noqa: E731
    m.update(vqaNovOpenSFTcand=f1d(get(B, "folds", "novel", "SFT + candidates", "open")),
             vqaNovClosedSFTcand=f1d(get(B, "folds", "novel", "SFT + candidates", "closed")),
             vqaNovOpenRetrained=f1d(get(X, "retrained", "open")), vqaNovClosedRetrained=f1d(get(X, "retrained", "closed")),
             pRetrained=fp(get(X, "retrained", "vs_candx_open")), dRetrained=f1d(get(X, "retrained", "vs_candx_open", "diff")),
             vqaNovIdSFTraw=f1d(get(X, "types", "SFT + raw cases", "id")), vqaNovIdCanDx=f1d(get(X, "types", "CanDx", "id")),
             vqaNovIdTop=f1d(get(X, "types", "Memory top-1", "id")),
             vqaNovOtherSFTraw=f1d(get(X, "types", "SFT + raw cases", "other")),
             vqaNovOtherCanDx=f1d(get(X, "types", "CanDx", "other")),
             vqaNovOpenHybrid=f1d(get(X, "hybrid_post_hoc", "open")), pHybrid=fp(get(X, "hybrid_post_hoc", "vs_candx_open")),
             vqaNovOpenCanDxZero=f1d(get(X, "rename", "candx0_open")), vqaNovOpenCanDxSub=f1d(get(X, "rename", "candx_open_same")),
             pVqaRename=fp(get(X, "rename")))
    tnr, tns = get(B, "tests", "folds novel: CanDx vs SFT + raw cases"), get(B, "tests", "folds novel: CanDx vs SFT")
    trn, trs = get(A, "tests", "novel_full_rename"), get(A, "tests", "seen_seen_rename")
    tph, tlf = get(A, "tests", "novel_photo1_primary"), get(R3 or {}, "tests", "novel_full_CanDx: learned vs free text")
    cr = lambda a, *k: get(Cr, "folds", "full", "CanDx", a, *k)  # noqa: E731
    ows = lambda a, k: get(R or {}, "full", "CanDx", "subsample", a, k)  # noqa: E731
    lbs = lambda a, k: get(R3 or {}, "open_world", "full", "CanDx", "subsample", a, k)  # noqa: E731
    m.update(pVqaNovOpen="n/a" if tnr is None else fmt_p(tnr["open_p"]),
             pVqaNovOpenSFT="n/a" if tns is None else fmt_p(tns["open_p"]),
             pVqaNovClosed="n/a" if tnr is None else fmt_p(tnr["closed_p"]),
             vqaSeenOpenSFT=f1d(get(B, "folds", "seen_seenmem", "SFT", "open")),
             vqaSeenClosedSFT=f1d(get(B, "folds", "seen_seenmem", "SFT", "closed")),
             vqaSeenOpenCanDx=f1d(get(B, "folds", "seen_seenmem", "CanDx", "open")),
             vqaSeenClosedCanDx=f1d(get(B, "folds", "seen_seenmem", "CanDx", "closed")),
             nRename="n/a" if trn is None else str(trn["n"]),
             dRenameSeen=f1d(get(trs, "diff")), pRenameSeen="n/a" if trs is None else fmt_p(trs["p"]),
             dxPhotoP="n/a" if tph is None else fmt_p(tph["p"]), pLearnedFree="n/a" if tlf is None else fmt_p(tlf["p"]),
             setNovelB=f1d(cr("0.2", "shift_novel", "set_size"), 2),
             shareAnswerB=pw(cr("0.2", "deployed_all", "share_answer")),
             shareDiffB=pw(cr("0.2", "deployed_all", "share_differential")),
             shareEscB=pw(cr("0.2", "deployed_all", "share_escalate")),
             harmAnswerB=pw(cr("0.2", "deployed_all", "wrong_answer")),
             owViolB=pw(ows("0.2", "violation_share")), owTruthB=pw(ows("0.2", "truth_in_set")),
             owSetB=f1d(ows("0.2", "set_size"), 2), owAnswerB=pw(ows("0.2", "share_answer")),
             owDiffB=pw(ows("0.2", "share_differential")), owEscB=pw(ows("0.2", "share_escalate")),
             owHarmB=pw(ows("0.2", "wrong_answer")),
             lbViolA=pw(lbs("0.1", "violation_share")), lbTruthA=pw(lbs("0.1", "truth_in_set")),
             lbSetA=f1d(lbs("0.1", "set_size"), 2), lbAnswerA=pw(lbs("0.1", "share_answer")),
             lbDiffA=pw(lbs("0.1", "share_differential")), lbHarmA=pw(lbs("0.1", "wrong_answer")),
             lbViol=pw(lbs("0.2", "violation_share")))
    missing = [k for k in MACRO_NAMES if k not in m]
    assert not missing, missing
    return m


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else ("inf" if x > 0 else ("-inf" if x < 0 else None))
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def main() -> None:
    print(f"plan 14 analysis: inputs {IN.resolve()}, outputs {W.resolve()}, VQA data {DATA}, {N_SPLITS} splits")
    W.mkdir(parents=True, exist_ok=True)
    D = Dx()
    if D.items:
        print("  items: " + ", ".join(f"{s} {len(v)}" for s, v in D.items.items()))
    A = section_a(D)
    B, _, bctx = section_b(D)
    B2 = section_b2(D, B, bctx)
    Cr = section_c(D)
    R = section_c2(D)
    R3 = section_c3(D)
    print("\n== D. tables, figures, numbers ==")
    write_tables(A, B, Cr)
    write_openworld_table(R)
    write_rerank_table(R3)
    figs = write_figures(D, A)
    m = macros(D, A, B, Cr, R, R3, B2)
    (W / "numbers.tex").write_text("% generated by future/14_candx/analysis.py -- do not edit\n" +
                                   "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    summary = {"A_diagnosis": A, "B_vqa": B, "B2_vqa_extras": B2, "C_differential": Cr, "C2_open_world": R, "C3_post_hoc": R3, "macros": m, "figures": figs, "notes": NOTES,
               "settings": {"n_splits": N_SPLITS, "alphas": ALPHAS, "n_boot": N_BOOT, "seed": RNG_SEED,
                            "match_f1": MATCH, "violation_margin": VIOL_MARGIN}}
    (W / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    na = [k for k, v in m.items() if v == "n/a"]
    print(f"  wrote numbers.tex ({len(m)} macros, {len(na)} n/a), tab_diagnosis/vqa/differential.tex, {figs}, summary.json")
    print("\n== key numbers ==")
    for k in ("dxNovSFT", "dxNovSFTraw", "dxNovSFTcand", "dxNovTop", "dxNovCanDx", "dxNovCanDxZero", "dxNovOracle",
              "dPrimary", "pPrimary", "dRename", "pRename", "dSeen", "pSeen", "vqaClosedCanDx", "vqaOpenCanDx",
              "covSeen", "covViol", "covNovel", "setSeen", "shareAnswer", "shareDiff", "shareEsc", "harmAnswer",
              "owCov", "owCovB", "owCovPooled", "owViol", "owSet", "owAnswer", "owDiff", "owEsc", "owHarm", "owTruth",
              "owEscSeenCal", "rrStudent", "rrTop", "rrLearned", "rrLearnedSeen", "pLearnedTop", "lbCov", "lbSet",
              "lbAnswer", "lbDiff", "lbEsc", "lbHarm", "lbTruth", "lbCovA", "lbEscA", "lsCov", "lsEsc"):
        print(f"  {k:<16} {m[k]}")
    if na:
        print("  n/a: " + " ".join(na))


if __name__ == "__main__":
    main()
