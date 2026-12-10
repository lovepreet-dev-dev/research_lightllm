"""Plan 14 (CanDx): certified differential diagnosis helpers + an end-to-end run of the analysis on a mock tree.

``make_mock(root)`` writes a small but complete synthetic ``outputs/f14`` + ``cache/f14`` tree (and a mock
VQA-Bench ground truth under ``root/data``) that follows the file contracts of ``future/14_candx/README.md``.
Write one by hand with ``python tests/test_differential.py <root>``.
"""
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agrivlm.monitor.differential import (ANSWER, DIFFERENTIAL, ESCALATE, NONE, Item, OWArrays, action,
                                          category_splits, conditional_logit_probs, dedupe, evaluate,
                                          fit_conditional_logit, fit_logistic, lac_quantile, lac_set,
                                          memory_pool, nonconformity, open_world_item, predict_logistic,
                                          sampling_pool, split_coverage, student_pool, weighted_lac_quantile)

AGRI = Path(__file__).resolve().parents[1]
MACROS_MD = AGRI / "future/14_candx/MACROS.md"
ANALYSIS = AGRI / "future/14_candx/analysis.py"


# ----------------------------------------------------------------------------------------- unit tests
def test_lac_quantile_finite_sample_correction():
    s = np.arange(1, 10, dtype=float)               # n = 9
    assert lac_quantile(s, 0.1) == 9.0              # ceil(10 * 0.9) = 9th smallest
    assert lac_quantile(s, 0.2) == 8.0              # ceil(10 * 0.8) = 8
    assert lac_quantile(s[::-1], 0.5) == 5.0        # order does not matter: ceil(5) = 5
    assert math.isinf(lac_quantile(s[:8], 0.1))     # n = 8: ceil(9 * 0.9) = 9 > 8
    assert math.isinf(lac_quantile([], 0.1))


def test_infinite_nonconformity_when_truth_absent():
    assert math.isinf(nonconformity([0.7, 0.3], [False, False]))
    assert nonconformity([0.7, 0.3], [False, True]) == pytest.approx(0.7)
    assert nonconformity([0.5, 0.3, 0.2], [False, True, True]) == pytest.approx(0.7)   # best correct entry counts
    cal = [0.1] * 9 + [math.inf]
    assert math.isinf(lac_quantile(cal, 0.1))       # rank 10 of 10 is +inf
    assert lac_quantile(cal, 0.2) == pytest.approx(0.1)
    absent = Item(["a b", "c d"], [0.6, 0.4], [False, False])
    present = Item(["a b", "c d"], [0.6, 0.4], [True, False])
    r = evaluate([absent, present], math.inf)       # q = +inf: covered by convention, but always escalate
    assert r["coverage"] == 1.0 and r["share_escalate"] == 1.0 and r["wrong_answer"] == 0.0
    assert r["truth_in_set"] == 0.5                 # the absent truth is not really in the set
    r = evaluate([absent, present], 0.45)           # set = {"a b"}: answer; the absent item is a wrong answer
    assert r["coverage"] == 0.5 and r["share_answer"] == 1.0 and r["wrong_answer"] == 0.5


def test_lac_set_and_policy():
    p = np.array([0.55, 0.30, 0.10, 0.05])
    assert lac_set(p, 0.5).tolist() == [True, False, False, False]
    assert lac_set(p, 0.75).tolist() == [True, True, False, False]
    assert lac_set(p, math.inf).all()
    assert action(1) == ANSWER
    assert action(2) == action(3) == DIFFERENTIAL
    assert action(0) == action(4) == ESCALATE
    assert action(1, math.inf) == ESCALATE
    items = [Item(["x"], [1.0], [True]), Item(["x", "y"], [0.5, 0.5], [False, True]),
             Item(["x", "y", "z", "w"], [0.25] * 4, [False, False, False, True])]
    r = evaluate(items, 0.8)                        # sizes 1, 2, 4
    assert r["share_answer"] == pytest.approx(1 / 3)
    assert r["share_differential"] == pytest.approx(1 / 3)
    assert r["share_escalate"] == pytest.approx(1 / 3)
    assert r["set_size"] == pytest.approx(7 / 3)
    assert r["coverage"] == 1.0 and r["wrong_answer"] == 0.0


def test_dedupe_and_pools():
    names = ["wheat rust", "Wheat rust.", "rust", "corn smut", ""]
    assert dedupe(names) == [0, 3]                  # F1("rust", "wheat rust") = 0.67 >= 0.5
    pool = [{"name": "wheat rust", "source": "memory", "category": "wheat_rust", "sum_logprob": -2.0, "n_tokens": 2},
            {"name": "corn smut", "source": "memory", "category": "corn_smut", "sum_logprob": -3.0, "n_tokens": 1},
            {"name": "Wheat rust", "source": "greedy", "category": None, "sum_logprob": -0.1, "n_tokens": 2}]
    n, p, src = student_pool(pool)
    assert n == ["wheat rust", "corn smut"] and src == ["memory", "memory"]
    assert p.sum() == pytest.approx(1.0)
    assert p[0] / p[1] == pytest.approx(math.exp(2.0))      # mean token log-prob -1 vs -3
    reps, q = sampling_pool(["corn smut", "corn smut", "rice blast", "Corn smut", "apple scab", ""])
    assert reps == ["corn smut", "rice blast", "apple scab"]
    assert q.tolist() == pytest.approx([0.6, 0.2, 0.2])
    n, p = memory_pool([{"name": "a b", "sim": 0.80}, {"name": "c d", "sim": 0.75}, {"name": "A B", "sim": 0.5}])
    assert n == ["a b", "c d"] and p[0] / p[1] == pytest.approx(math.e)   # temperature 0.05


def test_item_correctness_uses_official_f1():
    it = Item.from_pool(["rice blast disease", "corn smut"], [0.7, 0.3], ["rice blast", "Magnaporthe oryzae"])
    assert it.correct.tolist() == [True, False]     # F1 = 0.8
    assert it.score == pytest.approx(0.3)


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_coverage_on_exchangeable_sample(alpha):
    rng = np.random.default_rng(1)
    items = []
    for _ in range(300):
        p = rng.dirichlet(np.ones(6))
        y = rng.choice(6, p=p)
        correct = np.zeros(6, bool)
        if rng.random() > 0.08:                     # 8% of items: truth not in the pool (+inf)
            correct[y] = True
        items.append(Item([f"n{j}" for j in range(6)], p, correct))
    scores = [it.score for it in items]
    assert sum(math.isinf(s) for s in scores) > 0
    r = split_coverage(scores, alpha, n_splits=2000, seed=0)
    assert r["mean_coverage"] >= 1 - alpha - 0.005
    assert r["coverage"].shape == (2000,)
    # the same with fresh exchangeable samples per split (marginal guarantee)
    cov = []
    for b in range(300):
        s = np.array([items[i].score for i in rng.choice(300, 120, replace=False)])
        q = lac_quantile(s[:60], alpha)
        cov.append((s[60:] <= q).mean())
    assert np.mean(cov) >= 1 - alpha - 0.01


# ------------------------------------------------------------------------- Addendum A: open-world differential
def test_open_world_item_and_actions():
    it = open_world_item(["a b", "c d"], [0.75, 0.25], [False, False], 0.2)
    assert it.names[0] == NONE and it.probs.tolist() == pytest.approx([0.2, 0.6, 0.2])
    assert it.correct.tolist() == [True, False, False] and it.score == pytest.approx(0.8)   # truth = NONE
    items = [open_world_item(["x y"], [1.0], [True], 0.05),                       # set {x y} -> answer, right
             open_world_item(["x y", "z w"], [0.5, 0.5], [False, True], 0.02),    # 2 names -> differential
             open_world_item(["x y"], [1.0], [False], 0.9),                       # NONE in set -> escalate
             open_world_item(["x y"], [1.0], [False], 0.01)]                      # answer, wrong
    r = OWArrays(items).evaluate(np.arange(4), 0.6)
    assert r["share_answer"] == 0.5 and r["share_differential"] == 0.25 and r["share_escalate"] == 0.25
    assert r["wrong_answer"] == 0.25 and r["truth_in_set"] == 0.5 and r["coverage"] == 0.75
    r = OWArrays(items).evaluate(np.arange(4), math.inf)
    assert r["share_escalate"] == 1.0 and r["coverage"] == 1.0


def test_weighted_quantile_and_logistic():
    s = np.arange(1, 10, dtype=float)
    for a in (0.1, 0.2, 0.5):                      # one image per category = ordinary LAC quantile
        assert weighted_lac_quantile(s, np.arange(9), a) == lac_quantile(s, a)
    # category 0 has 3 images (mass 1/3 each), categories 1, 2 one each: masses .33 .33 .33 1 1 (+1 at inf), m = 3
    assert weighted_lac_quantile([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0, 0, 1, 2], 0.5) == pytest.approx(0.4)
    assert math.isinf(weighted_lac_quantile([0.1, 0.2], [0, 1], 0.1))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(0.5 + 2 * X[:, 0] - X[:, 1])))).astype(float)
    b = fit_logistic(X, y)
    assert b == pytest.approx([0.5, 2.0, -1.0], abs=0.25)
    assert predict_logistic(b, X).shape == (2000,)


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_category_level_coverage_subsampling(alpha):
    """Hierarchical data, exchangeable categories (shared category effect, varying sizes) -> the one-image-per-
    category threshold covers >= 1 - alpha of new-category images on average."""
    rng = np.random.default_rng(3)
    covs = []
    for rep in range(8):
        items, groups = [], []
        for c in range(30):
            d = rng.normal()                       # category difficulty, shared by its images
            for _ in range(int(rng.integers(2, 9))):
                p = rng.dirichlet(np.ones(4) * np.exp(d))
                y = rng.choice(4, p=p)
                correct = np.zeros(4, bool)
                if rng.random() > 1 / (1 + np.exp(-(d - 1.5))):
                    correct[y] = True
                items.append(open_world_item([f"n{j}" for j in range(4)], p, correct,
                                             float(1 / (1 + np.exp(-(d - 1.0 + rng.normal(0, 0.5)))))))
                groups.append(c)
        res = category_splits(OWArrays(items), groups, (alpha,), n_splits=150, seed=rep)
        covs += [e["coverage"] for e in res["subsample"][alpha]]
    assert np.mean(covs) >= 1 - alpha - 0.01


def test_conditional_logit_recovers_weights():
    rng = np.random.default_rng(7)
    w_true = np.array([1.5, -1.0, 0.5])
    Xs, Cs = [], []
    for _ in range(3000):
        X = rng.normal(size=(int(rng.integers(3, 7)), 3))
        c = np.zeros(len(X), bool)
        c[rng.choice(len(X), p=conditional_logit_probs(w_true, X))] = True
        Xs.append(X)
        Cs.append(c)
    Xs.append(rng.normal(size=(4, 3)))           # an item without a correct entry is ignored
    Cs.append(np.zeros(4, bool))
    w = fit_conditional_logit(Xs, Cs)
    assert w == pytest.approx(w_true, abs=0.15)
    assert conditional_logit_probs(w, Xs[0]).sum() == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------- mock tree
CROPS = "apple corn rice wheat tomato potato citrus grape cotton mango banana peach pear soybean coffee cocoa tea onion garlic carrot".split()
PESTS = "scab smut blast aphid wilt beetle canker mildew bollworm hopper weevil thrips mite rot blight rust borer moth nematode leafminer".split()
CATS = [f"{c}_{p}" for c, p in zip(CROPS, PESTS)]
N_TRAIN, N_TEST = 6, 2
MODELS_FULL = ["sft_s0", "sft_s1", "sft_s2", "candx_s0", "candx_s1", "candx_s2", "candx0_s0", "raft_s0"]
MODELS_FOLD = ["sft_s0", "candx_s0", "candx0_s0"]


def _gold(c):
    return [c.replace("_", " "), c.split("_")[1]]


def _w(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _lp(text, rng):
    return [round(-abs(rng.gauss(0.3, 0.3)), 3) for _ in range(len(str(text).split()) + 1)]


def make_mock(root, seed=0):
    """Write a synthetic plan-14 tree under root: outputs/f14, cache/f14 and data/vqa (VQA ground truth)."""
    root = Path(root)
    rng = random.Random(seed)
    O, C = root / "outputs/f14", root / "cache/f14"
    for d in (O, C / "ctx", root / "data/vqa"):
        d.mkdir(parents=True, exist_ok=True)
    order = CATS[:]
    rng.shuffle(order)
    folds = [sorted(order[i::5]) for i in range(5)]
    (O / "folds.json").write_text(json.dumps({"seed": 2026, "folds": folds}))
    (C / "names.json").write_text(json.dumps({"gold": {c: _gold(c) for c in CATS},
                                              "canonical": {c: c.replace("_", " ") for c in CATS}}))
    imgs = {c: [(f"{c}_{i}.jpg", "train" if i < N_TRAIN else "test") for i in range(N_TRAIN + N_TEST)] for c in CATS}
    val = {f"{c}_0.jpg" for c in CATS}
    question = "What is the name of the pest or disease in the picture?"

    def item(img, cat, split, role):
        return {"item_id": img, "image": img, "image_path": f"/data/{img}", "category": cat, "split": split,
                "role": role, "question": question}

    items = {"full": [item(i, c, s, "cal" if i in val else "seen") for c in CATS for i, s in imgs[c]
                      if s == "test" or i in val]}
    for f, held in enumerate(folds):
        rows = []
        for c in CATS:
            for i, s in imgs[c]:
                if c in held:
                    rows.append(item(i, c, s, "novel"))
                elif s == "test":
                    rows.append(item(i, c, s, "seen"))
                elif i in val:
                    rows.append(item(i, c, s, "cal"))
        items[f"fold{f}"] = rows
    for s, rows in items.items():
        _w(C / f"items_{s}.jsonl", rows)
    # VQA-Bench mock ground truth: three questions per test image (identification, yes/no, other open)
    qs, ans = [], []
    for c in CATS:
        for i, s in imgs[c]:
            if s != "test":
                continue
            for q, a, t in ((question, _gold(c)[0], "OPEN"), ("Is the leaf damaged?", rng.choice(["yes", "no"]), "CLOSED"),
                            ("How can farmers control it?", rng.choice(["spray neem oil", "remove infected leaves"]), "OPEN")):
                qid = len(qs)
                qs.append({"question_id": qid, "image": i, "question": q})
                ans.append({"question_id": qid, "image": i, "answer": a, "answer_type": t})
    _w(root / "data/vqa/agri_llava_vqa_test_question.jsonl", qs)
    (root / "data/vqa/agri_llava_vqa_test_answer.json").write_text(json.dumps(ans))
    q_cat = {q["question_id"]: q["image"].rsplit("_", 1)[0] for q in qs}

    def other(c, avoid=()):
        return rng.choice([x for x in CATS if x != c and x not in avoid])

    for s, rows in items.items():
        held = set(folds[int(s[4:])]) if s.startswith("fold") else set()
        mems = ["all"] if s == "full" else ["seen", "photo1", "full"]
        models = MODELS_FULL if s == "full" else MODELS_FOLD
        cands = {}
        for mem in mems:
            out = []
            for r in rows:
                c, nov = r["category"], r["role"] == "novel"
                p_in = {"all": 0.85, "full": 0.8 if nov else 0.85, "photo1": 0.5 if nov else 0.85,
                        "seen": 0.0 if nov else 0.85}[mem]
                avoid = held if mem == "seen" else ()
                cl = []
                while len(cl) < 5:
                    x = other(c, avoid)
                    if x not in cl:
                        cl.append(x)
                if rng.random() < p_in:
                    cl[0 if rng.random() < 0.6 else rng.randrange(1, 5)] = c
                sims = sorted((round(rng.uniform(0.4, 0.9), 2) for _ in range(5)), reverse=True)
                cand = [{"category": x, "name": x.replace("_", " "), "sim": sm} for x, sm in zip(cl, sims)]
                cands[(mem, r["item_id"])] = cand
                ctx = "Possible diagnoses: " + "; ".join(x["name"] for x in cand)
                ret = [{"image": f"{x}_1.jpg", "category": x, "sim": sm} for x, sm in zip(cl[:3], sims)]
                out.append({"item_id": r["item_id"], "context": ctx, "candidates": cand, "retrieved": ret})
            _w(C / "ctx" / f"items_{s}_{mem}_candx.jsonl", out)
            _w(C / "ctx" / f"items_{s}_{mem}_raw.jsonl",
               [{**o, "context": "Reference cases: Q: what is this? A: a leaf."} for o in out])
            vq = []
            for q in qs:
                c = q_cat[q["question_id"]]
                named = rng.random() < 0.3
                vq.append({"question_id": q["question_id"], "candidates": cands.get((mem, q["image"]), []), "retrieved": [],
                           "context": f"Q: what is it? A: {'it is ' + c.replace('_', ' ') if named else 'a damaged leaf'}."})
            _w(C / "ctx" / f"vqa_{s}_{mem}_raw.jsonl", vq)
            _w(C / "ctx" / f"vqa_{s}_{mem}_candx.jsonl", vq)
        for model in models:
            fam = model.rsplit("_", 1)[0]
            ctxs = ["none"] + [f"{m}_{k}" for m in mems for k in (("raw",) if fam == "raft" else ("raw", "candx"))]
            for ctx in ctxs:
                mem, kind = (ctx.split("_") + [None])[:2] if ctx != "none" else (None, "none")
                preds = []
                for r in rows:
                    c, nov = r["category"], r["role"] == "novel"
                    cand = cands.get((mem, r["item_id"]), [])
                    in_c = any(x["category"] == c for x in cand)
                    if kind == "candx":
                        p = ({"sft": 0.55, "candx0": 0.7, "candx": 0.85}[fam] if in_c else (0.03 if nov else 0.35))
                    elif kind == "raw":
                        p = (0.3 if in_c else 0.02) if nov else 0.5
                    else:
                        p = 0.03 if nov else 0.45
                    if rng.random() < p:
                        a = rng.choice(_gold(c))
                    elif kind == "candx" and cand and rng.random() < 0.7:
                        a = next((x["name"] for x in cand if x["category"] != c), other(c).replace("_", " "))
                    else:
                        a = other(c).replace("_", " ")
                    preds.append({"item_id": r["item_id"], "answer": a, "token_logprobs": _lp(a, rng)})
                _w(O / s / f"{model}_items_{ctx}.jsonl", preds)
                if fam in ("sft", "candx") and kind == "candx" and model.endswith("_s0"):
                    pools = []
                    for r, pr in zip(rows, preds):
                        c = r["category"]
                        good = -0.4 if fam == "candx" else -0.9
                        pool = [{"name": x["name"], "source": "memory", "category": x["category"]} for x in cands[(mem, r["item_id"])]]
                        pool.append({"name": pr["answer"], "source": "greedy", "category": None})
                        for e in pool:
                            n_tok = len(e["name"].split()) + 1
                            ok = e["name"].lower() in [g.lower() for g in _gold(c)] or e["category"] == c
                            mu = good if ok else -2.0
                            e.update(n_tokens=n_tok, sum_logprob=round(n_tok * rng.gauss(mu, 0.7), 3))
                        pools.append({"item_id": r["item_id"], "pool": pool})
                    _w(O / s / f"{model}_cand_{mem}.jsonl", pools)
            # VQA predictions for the same model/context grid
            for ctx in ctxs:
                vp = []
                for q, a in zip(qs, ans):
                    c = q_cat[q["question_id"]]
                    nov = c in held
                    if a["answer_type"] == "CLOSED":
                        out = a["answer"] if rng.random() < 0.85 else ("no" if a["answer"] == "yes" else "yes")
                    else:
                        p = 0.05 if nov and ctx == "none" else (0.4 if nov else 0.5) + (0.15 if "candx" in ctx and fam == "candx" else 0)
                        out = a["answer"] if rng.random() < p else other(c).replace("_", " ")
                    vp.append({"question_id": q["question_id"], "answer": out, "token_logprobs": _lp(out, rng)})
                _w(O / s / f"{model}_vqa_{ctx}.jsonl", vp)
        samp = []
        for r in rows:
            c, nov = r["category"], r["role"] == "novel"
            wrong = [other(c).replace("_", " ") for _ in range(3)]
            samp.append({"item_id": r["item_id"], "samples": [c.replace("_", " ") if rng.random() < (0.05 if nov else 0.45)
                                                              else rng.choice(wrong) for _ in range(10)]})
        _w(O / s / "sft_s0_samples_none.jsonl", samp)
    return root


# --------------------------------------------------------------------------------------- end-to-end
def _macro_names_md():
    rows = [ln for ln in MACROS_MD.read_text().splitlines() if ln.lstrip().startswith("|")]   # table rows only
    return set(re.findall(r"`\\([A-Za-z]+)`", "\n".join(rows)))


def _run_analysis(root, out, splits=100):
    env = {**os.environ, "F14_IN": str(root), "F14_WRITE": str(out), "F14_DATA": str(Path(root) / "data"),
           "F14_SPLITS": str(splits), "MPLBACKEND": "Agg",
           "PYTHONPATH": os.pathsep.join([str(AGRI / "src"), os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, str(ANALYSIS)], cwd=AGRI, env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    defined = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", (Path(out) / "numbers.tex").read_text()))
    return r.stdout, defined


def test_macro_list_matches_contract():
    sys.path.insert(0, str(ANALYSIS.parent))
    src = ANALYSIS.read_text()
    block = src[src.index('MACRO_NAMES = """') + 17:]
    names = set(block[:block.index('"""')].split())
    assert names == _macro_names_md()


def test_analysis_end_to_end_on_mock(tmp_path):
    root = make_mock(tmp_path / "mock")
    stdout, m = _run_analysis(root, tmp_path / "out")
    need = _macro_names_md()
    assert need and need <= set(m), sorted(need - set(m))
    assert all(v.strip() for v in m.values())
    expect_na = {"cpuPlain", "cpuCandx"}         # not measured in the mock
    na = {k for k, v in m.items() if v == "n/a"}
    assert na == expect_na, sorted(na)
    assert m["nFolds"] == "5" and m["nCategories"] == str(len(CATS))
    assert m["nNovelImages"] == str(len(CATS) * (N_TRAIN + N_TEST))   # every image once as novel
    assert m["nIdQuestions"] == str(len(CATS) * N_TEST)
    assert re.fullmatch(r"<0\.001|[01]\.\d{3}", m["pPrimary"])
    assert float(m["dxNovCanDx"]) > float(m["dxNovSFT"])            # the mock is built that way
    assert 0 <= float(m["covSeen"]) <= 100 and float(m["setSeen"]) > 0
    assert re.fullmatch(r"\[-?\d+\.\d, -?\d+\.\d\]", m["ciSeen"]), m["ciSeen"]
    assert float(m["truthNovel"]) <= float(m["covNovel"])          # escalations by an infinite threshold do not count
    assert 0 <= float(m["owCov"]) <= 100 and float(m["owSet"]) > 0
    assert (tmp_path / "out/tab_openworld.tex").stat().st_size > 0
    assert (tmp_path / "out/tab_rerank.tex").stat().st_size > 0 and "POST HOC" in stdout
    assert 0 <= float(m["rrLearned"]) <= 100 and 0 <= float(m["lbCov"]) <= 100
    assert float(m["vqaNovOpenHybrid"]) >= 0 and re.fullmatch(r"<0\.001|[01]\.\d{3}", m["pRetrained"])
    s = json.loads((tmp_path / "out/summary.json").read_text())
    assert s["C_differential"]["folds"]["full"]["CanDx"]["0.1"]["validity_seen"]["n_splits"] == 100
    for f in ("tab_diagnosis.tex", "tab_vqa.tex", "tab_differential.tex", "fig_coverage.pdf", "fig_memory.pdf"):
        assert (tmp_path / "out" / f).stat().st_size > 0, f
    assert "== key numbers ==" in stdout


def test_analysis_with_missing_inputs(tmp_path):
    root = tmp_path / "partial"
    (root / "outputs/f14").mkdir(parents=True)
    (root / "outputs/f14/folds.json").write_text(json.dumps({"seed": 2026, "folds": [["a_b"], ["c_d"]]}))
    stdout, m = _run_analysis(root, tmp_path / "out", splits=10)
    assert _macro_names_md() <= set(m)
    assert m["nFolds"] == "2" and m["dxNovCanDx"] == "n/a" and m["covSeen"] == "n/a"
    assert "[skip]" in stdout


if __name__ == "__main__":
    print(make_mock(Path(sys.argv[1])))
