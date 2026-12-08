"""Plan 13 analysis (cpuq): every number, table and figure of paper 3, from prediction files and embeddings.

Sections (each skipped with a note when its inputs are missing, so partial results can be inspected):
  A  novelty detection: AUROC of every signal for unseen-category questions / images, per split, mean over seeds
  B  in-distribution error detection on seen-category questions (the job the confidence keeps)
  C  three-way routing (edge / cloud teacher / expert) vs confidence-only escalation
  D  learning new categories from the case memory without retraining (SFT / RAFT x memories)
  E  outbreak alarm: conformal test martingale on simulated query streams
Writes outputs/f13/summary.json, outputs/f13/tab_*.tex and outputs/f13/fig_*.pdf.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from escalation import confidences  # noqa: E402
from paper_numbers import Runs, fmt_p, paired_p  # noqa: E402

from agrivlm.data import build_train_pairs, load_vqa_bench  # noqa: E402
from agrivlm.eval.selective import auroc  # noqa: E402
from agrivlm.monitor import (conformal_pvalues, first_alarm, mixture_martingale, online_pvalues,  # noqa: E402
                             token_f1, topk_mean)

ROOT = Path("~/data/agri_llava").expanduser()
O = Path("outputs/f13")
W = Path(os.environ.get("F13_WRITE", O))   # where summary.json, tab_*.tex and fig_*.pdf go (a test run: elsewhere)
SPLITS, SEEDS = (0, 1, 2), (0, 1, 2)
OLD = {0: "outputs/e4b", 1: "outputs/f09/split1", 2: "outputs/f09/split2"}   # paper-1 held-out runs + teachers
RNG = 0
N_BOOT = 2000
NEAR_DUP = 0.95


# ----------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self):
        self.test = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
        for r in self.test:
            r["image_path"] = str(ROOT / "vqa/images" / r["image"])
        self.train = build_train_pairs(ROOT, ("vqa",))
        self.R = Runs(self.test)
        self.closed = self.R.closed
        self.types = [r["answer_type"] for r in self.test]
        self.te_imgs = sorted({r["image_path"] for r in self.test})
        self.q_img = np.array([self.te_imgs.index(r["image_path"]) for r in self.test])
        self.tr_imgs = sorted({t["image_path"] for t in self.train})
        cat_of = {t["image_path"]: t["category"] for t in self.train}
        self.tr_cat = np.array([cat_of[p] for p in self.tr_imgs])
        self.held = {s: set(json.loads((ROOT / f"heldout_categories_split{s}.json").read_text())) for s in SPLITS}
        self.nov_q = {s: np.array([r["category"] in self.held[s] for r in self.test]) for s in SPLITS}
        self.nov_i = {s: np.array([np.any(self.nov_q[s][self.q_img == i]) for i in range(len(self.te_imgs))]) for s in SPLITS}
        z = np.load("cache/f13/emb_vqa.npz", allow_pickle=True)
        pos = {p: i for i, p in enumerate(z["paths"].tolist())}
        self.views = {v: (z[v][[pos[p] for p in self.tr_imgs]].astype(np.float64), z[v][[pos[p] for p in self.te_imgs]].astype(np.float64))
                      for v in z.files if v != "paths"}
        vj = json.loads((O / "view.json").read_text())
        self.view, self.k = vj["chosen"]["view"], vj["chosen"]["k"]
        # near-duplicates (plan-12 definition: CLIP cosine >= 0.95): training pairs, and test images with one in training
        Ctr, Cte = self.views["clip"]
        self.dup_tr = (Ctr @ Ctr.T) >= NEAR_DUP
        self.te_maxdup = (Cte @ Ctr.T)                     # test x train CLIP similarity

    def familiarity(self, s, view=None, k=None):
        """(test-image familiarity, reference familiarity of the memory images) for split s (memory = seen).

        Reference scores: each memory image against the memory without itself and without its near-duplicates
        (a new photo of a known category is rarely a near-copy of a stored one; keeping near-copies would make
        the reference scores too high and the novelty test anti-conservative)."""
        Xtr, Xte = self.views[view or self.view]
        mem = ~np.isin(self.tr_cat, list(self.held[s])) if s is not None else np.ones(len(self.tr_imgs), bool)
        k = k or self.k
        S = Xtr[mem] @ Xtr[mem].T
        S[self.dup_tr[np.ix_(mem, mem)]] = -np.inf          # includes the diagonal (self-similarity 1 >= 0.95)
        return topk_mean(Xte @ Xtr[mem].T, k), topk_mean(S, k)

    def near_dup_test(self, s):
        """Test images that have a near-duplicate among the memory images of split s."""
        mem = ~np.isin(self.tr_cat, list(self.held[s]))
        return (self.te_maxdup[:, mem] >= NEAR_DUP).any(1)

    def load(self, path):
        f = Path(path)
        if not f.exists():
            return None
        run = self.R.load(str(f))[0]
        return run


def q_to_img(x, D):
    return np.array([x[D.q_img == i].mean() for i in range(len(D.te_imgs))])


def boot_auroc(score, label, groups, rng):
    """AUROC with a bootstrap 95% CI that resamples whole images (questions of one image move together)."""
    a = auroc(score, label)
    g = np.unique(groups)
    idx_by = {x: np.where(groups == x)[0] for x in g}
    bs = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx_by[x] for x in rng.choice(g, g.size)])
        if 0 < label[pick].sum() < pick.size:
            bs.append(auroc(score[pick], label[pick]))
    return a, (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


# ------------------------------------------------------------------------------------- language signals
def language_signals(run, D, s, prefix):
    """Novelty scores (higher = more novel) from one prediction file and its side files."""
    pred = run["pred"]
    c = confidences(pred, D.types)
    out = {"type-aware confidence": 1 - c["type_aware"], "mean token prob.": 1 - c["mean_prob"],
           "min token prob.": 1 - c["min_prob"], "token entropy": 1 - c["entropy"]}
    if all("token_max_logits" in p for p in pred):
        out["max logit (1st token)"] = -np.array([p["token_max_logits"][0] for p in pred])
        out["energy (1st token)"] = -np.array([p["token_logsumexp"][0] for p in pred])
    sf = Path(f"{prefix}_samples.jsonl")
    if sf.exists():
        samp = {x["question_id"]: x["samples"] for x in map(json.loads, sf.read_text().splitlines()) if x}
        agree, distinct = [], []
        for r, p in zip(D.test, pred):
            ss = samp[r["question_id"]]
            agree.append(np.mean([token_f1(p["answer"], x) >= 0.5 for x in ss]))
            distinct.append(len({" ".join(x.lower().split()) for x in ss}))
        out["self-consistency (5 samples)"] = 1 - np.array(agree)
        out["distinct samples"] = np.array(distinct, float)
    hf = Path(f"{prefix}_hidden.npz")
    if hf.exists():
        h = np.load(hf, allow_pickle=True)
        te, tr = h["test"].astype(np.float64), h["train"].astype(np.float64)
        ten, trn = te / np.linalg.norm(te, axis=1, keepdims=True), tr / np.linalg.norm(tr, axis=1, keepdims=True)
        out["hidden-state kNN"] = -(ten @ trn.T).max(1)
        cats = h["train_category"]
        mu = {c: tr[cats == c].mean(0) for c in np.unique(cats)}
        cen = tr - np.stack([mu[c] for c in cats])
        cov = cen.T @ cen / len(tr)
        cov = 0.9 * cov + 0.1 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])   # fixed shrinkage
        P = np.linalg.inv(cov)
        M = np.stack([np.einsum("ij,jk,ik->i", te - m, P, te - m) for m in mu.values()], 1)
        out["hidden-state Mahalanobis"] = M.min(1)
    return out


def teacher_disagreement(run, teacher):
    d = []
    for p, t in zip(run["pred"], teacher["pred"]):
        d.append(1 - token_f1(p["answer"], t["answer"]))
    return np.array(d)


# ------------------------------------------------------------------------------------------- section A
def section_a(D, summ, tex):
    rng = np.random.default_rng(RNG)
    rows = {}            # signal -> split -> list of AUROCs (per seed), question level
    rows_img = {}
    def add(name, s, score_q, img_level=None):
        rows.setdefault(name, {}).setdefault(s, []).append(auroc(score_q, D.nov_q[s]))
        si = img_level if img_level is not None else q_to_img(score_q, D)
        rows_img.setdefault(name, {}).setdefault(s, []).append(auroc(si, D.nov_i[s]))
    for s in SPLITS:
        for v in D.views:
            for k in (1, 3):
                fam, _ = D.familiarity(s, v, k)
                name = f"visual familiarity: {v}, k={k}"
                add(name, s, -fam[D.q_img], -fam)
        teacher = D.load(f"{OLD[s]}/teacher.jsonl")
        for seed in SEEDS:
            run = D.load(O / f"split{s}/sft_s{seed}.jsonl")
            if run is None:
                continue
            for name, sc in language_signals(run, D, s, O / f"split{s}/sft_s{seed}").items():
                add(f"SFT: {name}", s, sc)
            if teacher is not None:
                add("SFT: teacher disagreement", s, teacher_disagreement(run, teacher))
            raft = D.load(O / f"split{s}/raft_s{seed}_seen_nd.jsonl")
            if raft is not None:
                for name, sc in language_signals(raft, D, s, O / f"split{s}/raft_s{seed}").items():
                    if name == "type-aware confidence":
                        add(f"RAFT+memory: {name}", s, sc)
        for fam_name, pat in (("paper-1 SFT (VQA+instr.)", "sft"), ("paper-1 on-policy KD", "gkd_rkl_cb")):
            for seed in SEEDS:
                run = D.load(f"{OLD[s]}/{pat}_s{seed}.jsonl")
                if run is not None:
                    add(f"{fam_name}: type-aware confidence", s, 1 - confidences(run["pred"], D.types)["type_aware"])
        zs = D.load("outputs/e1/zs_internvl3_1b.jsonl")
        if zs is not None:
            add("zero-shot InternVL3-1B: type-aware confidence", s, 1 - confidences(zs["pred"], D.types)["type_aware"])
        w = D.load(O / f"split{s}/wise_s0.jsonl")
        if w is not None:
            add("WiSE-FT (alpha=0.5): type-aware confidence", s, 1 - confidences(w["pred"], D.types)["type_aware"])
    res = {}
    for name in rows:
        per = {s: float(np.mean(v)) for s, v in rows[name].items()}
        per_i = {s: float(np.mean(v)) for s, v in rows_img[name].items()}
        res[name] = {"question_auroc": per, "image_auroc": per_i, "mean_q": float(np.mean(list(per.values()))),
                     "mean_img": float(np.mean(list(per_i.values()))), "n_runs": {s: len(v) for s, v in rows[name].items()}}
    # CI for the chosen monitor, pooled over splits (image-level, resampling images within each split)
    ours = f"visual familiarity: {D.view}, k={D.k}"
    ci, nodup, valid = {}, {}, {}
    for s in SPLITS:
        fam, cal = D.familiarity(s)
        ci[s] = boot_auroc(-fam, D.nov_i[s], np.arange(len(D.te_imgs)), rng)
        keep = ~(D.near_dup_test(s) & ~D.nov_i[s])          # drop seen test images with a near-copy in memory
        nodup[s] = {"auroc": auroc(-fam[keep], D.nov_i[s][keep]), "dropped_seen_images": int((~keep).sum())}
        p = conformal_pvalues(-cal, -fam)
        valid[s] = {f"alpha{a}": {"seen_flagged": float((p[~D.nov_i[s]] <= a).mean()),
                                  "seen_flagged_no_dup": float((p[keep & ~D.nov_i[s]] <= a).mean()),
                                  "unseen_flagged": float((p[D.nov_i[s]] <= a).mean())} for a in (0.05, 0.1, 0.2)}
        for v in D.views:          # the same check for every candidate encoder (k = chosen k)
            f2, _ = D.familiarity(s, v)
            nodup[s][v] = auroc(-f2[keep], D.nov_i[s][keep])
    summ["A_novelty"] = {"signals": res, "ours": ours, "ours_image_auroc_ci": ci, "near_dup_free": nodup,
                         "novelty_test_validity": valid,
                         "n_novel_images": {s: int(D.nov_i[s].sum()) for s in SPLITS},
                         "n_novel_questions": {s: int(D.nov_q[s].sum()) for s in SPLITS}}
    order = sorted(res, key=lambda n: -res[n]["mean_img"])
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Signal & Split 0 & Split 1 & Split 2 & Mean \\\\", "\\midrule"]
    for n in order:
        r = res[n]
        cells = " & ".join(f"{r['image_auroc'].get(s, float('nan')):.2f}" for s in SPLITS)
        lines.append(f"{n} & {cells} & {r['mean_img']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex["tab_novelty_all"] = "\n".join(lines)
    for n in order:
        print(f"A {n:<60} img {res[n]['mean_img']:.3f}  q {res[n]['mean_q']:.3f}  {res[n]['image_auroc']}")
    print("A near-duplicate-free:", json.dumps(nodup))
    print("A novelty-test validity:", json.dumps(valid))


def _rank(x):
    """Ranks scaled to [0, 1] (ties averaged), for an equal-weight fusion of two scores."""
    from paper_numbers import _avg_ranks
    return _avg_ranks(np.asarray(x, float)) / max(1, len(x) - 1)


_UID_ANSWER = {}


def memory_support(run, D, s):
    """Agreement of the student's answers with the answers of its 5 reference cases (memory of seen categories,
    near-copies removed), weighted by image similarity; None if the retrieval file is missing."""
    from agrivlm.monitor import answer_support
    f = O / f"rag/test_seen_nd_split{s}.jsonl"
    if not f.exists():
        return None
    if not _UID_ANSWER:
        _UID_ANSWER.update({t["uid"]: t["answer"] for t in D.train})
    ret = {x["question_id"]: x["retrieved"] for x in map(json.loads, f.read_text().splitlines()) if x}
    out = []
    for r, p in zip(D.test, run["pred"]):
        hits = ret[r["question_id"]]
        out.append(answer_support(p["answer"], [_UID_ANSWER[h["uid"]] for h in hits], [max(h["sim"], 1e-6) for h in hits]))
    return np.array(out)


# ------------------------------------------------------------------------------------------- section B
def section_b(D, summ, tex):
    res = {}
    for s in SPLITS:
        seen = ~D.nov_q[s]
        for seed in SEEDS:
            run = D.load(O / f"split{s}/sft_s{seed}.jsonl")
            if run is None:
                continue
            err = run["score"] < 0.5
            sig = language_signals(run, D, s, O / f"split{s}/sft_s{seed}")
            fam, _ = D.familiarity(s)
            sig["visual familiarity (ours)"] = -fam[D.q_img]
            sup = memory_support(run, D, s)
            if sup is not None:
                sig["memory support (cross-modal)"] = 1 - sup
                tok = sig["type-aware confidence"]
                sig["confidence + memory support (rank mean)"] = _rank(tok) + _rank(1 - sup)
            for name, sc in sig.items():
                if 0 < err[seen].sum() < seen.sum():
                    res.setdefault(name, []).append(auroc(sc[seen], err[seen]))
                if 0 < err.sum() < err.size:
                    res.setdefault(name + " [all questions]", []).append(auroc(sc, err))
    summ["B_error_detection_seen"] = {n: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                          "n": len(v)} for n, v in res.items()}
    for n, v in sorted(res.items(), key=lambda x: -np.mean(x[1])):
        print(f"B {n:<40} error AUROC (seen) {np.mean(v):.3f}")


# ------------------------------------------------------------------------------------------- section C
def section_c(D, summ, tex):
    """Three-way routing. Expert answers are taken as correct (quality 1); the cloud is the held-out teacher."""
    rng = np.random.default_rng(RNG)
    out = {}
    for s in SPLITS:
        teacher = D.load(f"{OLD[s]}/teacher.jsonl")
        if teacher is None:
            continue
        fam, cal = D.familiarity(s)
        p_nov = conformal_pvalues(-cal, -fam)[D.q_img]
        nov = D.nov_q[s]
        for seed in SEEDS:
            run = D.load(O / f"split{s}/sft_s{seed}.jsonl")
            if run is None:
                continue
            sq, tq = run["score"], teacher["score"]
            conf = confidences(run["pred"], D.types)["type_aware"]
            for rep in range(20):
                imgs = rng.permutation(len(D.te_imgs))
                cal_i = np.isin(D.q_img, imgs[: len(imgs) // 2]); ev = ~cal_i
                for alpha in (0.05, 0.10):
                    for rate in (0.1, 0.2, 0.3):
                        thr = np.quantile(conf[cal_i & (p_nov > alpha)], rate, method="higher")
                        expert = p_nov <= alpha
                        cloud = ~expert & (conf < thr)
                        q3 = np.where(expert, 1.0, np.where(cloud, tq, sq))
                        off = expert | cloud
                        # confidence-only, same off-edge budget: least confident go to the cloud
                        budget = off[ev].mean()
                        thr2 = np.quantile(conf[cal_i], min(1.0, budget), method="higher")
                        esc2 = conf < thr2
                        q2 = np.where(esc2, tq, sq)
                        # confidence-only with the expert as the destination (oracle), same budget
                        q2e = np.where(esc2, 1.0, sq)
                        key = f"a{alpha}_r{rate}"
                        o = out.setdefault(key, {"ours": [], "conf_cloud": [], "conf_expert": [], "edge_only": [],
                                                 "novel_caught_ours": [], "novel_caught_conf": [], "seen_flagged": [],
                                                 "expert_load": [], "cloud_load": [], "novel_left_on_edge_ours": [],
                                                 "novel_left_on_edge_conf": []})
                        o["ours"].append(q3[ev].mean()); o["conf_cloud"].append(q2[ev].mean())
                        o["conf_expert"].append(q2e[ev].mean()); o["edge_only"].append(sq[ev].mean())
                        if (nov & ev).any():
                            o["novel_caught_ours"].append(expert[nov & ev].mean())
                            o["novel_caught_conf"].append(esc2[nov & ev].mean())
                            o["novel_left_on_edge_ours"].append((~off)[nov & ev].mean())
                            o["novel_left_on_edge_conf"].append((~esc2)[nov & ev].mean())
                        o["seen_flagged"].append(expert[~nov & ev].mean())
                        o["expert_load"].append(expert[ev].mean()); o["cloud_load"].append(cloud[ev].mean())
    summ["C_routing"] = {k: {m: float(np.mean(v)) * 100 for m, v in d.items()} for k, d in out.items()}
    if out:
        lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
                 "Budget & Edge only & Conf.\\ $\\to$ cloud & Conf.\\ $\\to$ expert & Ours & Novel caught (conf./ours) & Seen flagged \\\\",
                 "\\midrule"]
        for key, d in summ["C_routing"].items():
            lines.append(f"{key.replace('_', ' ')} & {d['edge_only']:.1f} & {d['conf_cloud']:.1f} & {d['conf_expert']:.1f} & "
                         f"{d['ours']:.1f} & {d['novel_caught_conf']:.0f} / {d['novel_caught_ours']:.0f} & {d['seen_flagged']:.1f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tex["tab_routing"] = "\n".join(lines)
        for key, d in summ["C_routing"].items():
            print(f"C {key}: " + "  ".join(f"{m} {v:.1f}" for m, v in d.items()))


# ------------------------------------------------------------------------------------------- section D
MEM_ROWS = [("SFT, no memory", "sft_s{seed}"), ("SFT + seen memory", "sft_s{seed}_seen_nd"), ("SFT + full memory", "sft_s{seed}_full_nd"),
            ("RAFT, no memory", "raft_s{seed}_none"), ("RAFT + seen memory", "raft_s{seed}_seen_nd"),
            ("RAFT + 1 expert image per new category", "raft_s{seed}_seen+1_nd"),
            ("RAFT + 2 expert images per new category", "raft_s{seed}_seen+2_nd"), ("RAFT + full memory", "raft_s{seed}_full_nd"),
            ("RAFT + full memory, near-copies kept", "raft_s{seed}_full"),
            ("RAFT+CCT, no memory", "cct_s{seed}_none"), ("RAFT+CCT + seen memory", "cct_s{seed}_seen_nd"),
            ("RAFT+CCT + 1 expert image per new category", "cct_s{seed}_seen+1_nd"),
            ("RAFT+CCT + 2 expert images per new category", "cct_s{seed}_seen+2_nd"),
            ("RAFT+CCT + full memory", "cct_s{seed}_full_nd"),
            ("RAFT+CCT + full memory, near-copies kept", "cct_s{seed}_full")]   # _nd: near-duplicates of the query removed


def parts(D, s):
    """Question groups for split s: unseen (new) categories, seen categories, and new-category identification questions."""
    from agrivlm.cct import ID_RE
    is_id = np.array([bool(ID_RE.search(r["question"])) for r in D.test])
    return (("novel", D.nov_q[s]), ("seen", ~D.nov_q[s]), ("novel_id", D.nov_q[s] & is_id))


def section_d(D, summ, tex):
    res, items = {}, {}
    for label, pat in MEM_ROWS:
        for s in SPLITS:
            for seed in SEEDS:
                run = D.load(O / f"split{s}/{pat.format(seed=seed)}.jsonl")
                if run is None:
                    continue
                for part, mask in parts(D, s):
                    c = 100 * run["score"][mask & D.closed].mean() if (mask & D.closed).any() else float("nan")
                    o = 100 * run["score"][mask & ~D.closed].mean()
                    res.setdefault(label, {}).setdefault(part, {}).setdefault(s, []).append((c, o))
                # per-question scores pooled over splits (for paired tests): average over seeds per split
                items.setdefault(label, {}).setdefault(s, []).append(run["score"])
    # references: models trained on ALL categories (retraining with the expert cases)
    refs = {"SFT retrained on all categories (plan 08)": [f"outputs/f08/vqa_e5_s{x}.jsonl" for x in SEEDS],
            "RAFT trained on all categories + full memory": [O / f"full/raft_s{x}_full_nd.jsonl" for x in SEEDS],
            "RAFT+CCT trained on all categories + full memory": [O / f"full/cct_s{x}_full_nd.jsonl" for x in SEEDS]}
    for label, files in refs.items():
        runs = [D.load(f) for f in files]; runs = [r for r in runs if r is not None]
        for s in SPLITS:
            for run in runs:
                for part, mask in parts(D, s):
                    c = 100 * run["score"][mask & D.closed].mean() if (mask & D.closed).any() else float("nan")
                    o = 100 * run["score"][mask & ~D.closed].mean()
                    res.setdefault(label, {}).setdefault(part, {}).setdefault(s, []).append((c, o))
            if runs:
                items.setdefault(label, {}).setdefault(s, []).extend(r["score"] for r in runs)
    for s in SPLITS:
        t = D.load(f"{OLD[s]}/teacher.jsonl")
        if t is not None:
            for part, mask in parts(D, s):
                res.setdefault("Teacher 7B (trained on seen categories)", {}).setdefault(part, {}).setdefault(s, []).append(
                    (100 * t["score"][mask & D.closed].mean() if (mask & D.closed).any() else float("nan"),
                     100 * t["score"][mask & ~D.closed].mean()))
            items.setdefault("Teacher 7B (trained on seen categories)", {}).setdefault(s, []).append(t["score"])
    table = {}
    for label, by_part in res.items():       # (not named `parts`: that would shadow the function in this scope)
        table[label] = {}
        for part, per in by_part.items():
            split_means = np.array([np.nanmean(v, 0) for v in per.values()])         # splits x (closed, open)
            seed_sd = float(np.mean([np.std([x[1] for x in v], ddof=1) if len(v) > 1 else 0.0 for v in per.values()]))
            table[label][part] = {"closed": float(split_means[:, 0].mean()), "open": float(split_means[:, 1].mean()),
                                  "per_split": {s: np.mean(v, 0).tolist() for s, v in per.items()}, "open_seed_sd": seed_sd,
                                  "splits": len(per)}
    # paired tests on novel questions, pooled over splits: per question, seed-averaged score of each method
    def pooled(label, part):
        out = []
        for s in SPLITS:
            if s not in items.get(label, {}):
                return None
            out.append(np.mean(items[label][s], 0)[dict(parts(D, s))[part]])
        return out
    tests = {}
    for a, b in (("RAFT + full memory", "SFT, no memory"), ("RAFT + full memory", "RAFT + seen memory"),
                 ("RAFT + 1 expert image per new category", "RAFT + seen memory"), ("SFT + full memory", "SFT, no memory"),
                 ("RAFT + full memory", "SFT retrained on all categories (plan 08)"),
                 ("RAFT + seen memory", "SFT, no memory"),
                 ("RAFT+CCT + full memory", "RAFT + full memory"), ("RAFT+CCT + full memory", "SFT, no memory"),
                 ("RAFT+CCT + 1 expert image per new category", "RAFT + 1 expert image per new category"),
                 ("RAFT+CCT + 2 expert images per new category", "RAFT + 2 expert images per new category"),
                 ("RAFT+CCT + seen memory", "RAFT + seen memory"),
                 ("RAFT+CCT + full memory", "SFT retrained on all categories (plan 08)")):
        for part in ("novel", "seen", "novel_id"):
            pa, pb = pooled(a, part), pooled(b, part)
            if pa is None or pb is None:
                continue
            closed_mask = np.concatenate([D.closed[dict(parts(D, s))[part]] for s in SPLITS])
            xa, xb = np.concatenate(pa), np.concatenate(pb)
            t = {"open_delta": float(100 * (xa[~closed_mask].mean() - xb[~closed_mask].mean())),
                 "open_p": paired_p(xa[~closed_mask], xb[~closed_mask]), "n_open": int((~closed_mask).sum())}
            if closed_mask.any():
                t.update(closed_delta=float(100 * (xa[closed_mask].mean() - xb[closed_mask].mean())),
                         closed_p=paired_p(xa[closed_mask], xb[closed_mask]), n_closed=int(closed_mask.sum()))
            tests[f"{a} vs {b} [{part}]"] = t
    summ["D_memory"] = {"table": table, "tests": tests}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{New categories} & \\multicolumn{2}{c}{Seen categories} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Model / memory & Closed & Open F1 & Closed & Open F1 \\\\", "\\midrule"]
    lines[2] = " & \\multicolumn{3}{c}{New categories} & \\multicolumn{2}{c}{Seen categories} \\\\"
    lines[3] = "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}"
    lines[4] = "Model / memory & Closed & Open F1 & Name F1 & Closed & Open F1 \\\\"
    lines[0] = "\\begin{tabular}{lccccc}"
    for label in [r[0] for r in MEM_ROWS] + list(refs) + ["Teacher 7B (trained on seen categories)"]:
        if label in table and "novel" in table[label]:
            n, se = table[label]["novel"], table[label].get("seen", {"closed": float("nan"), "open": float("nan")})
            ni = table[label].get("novel_id", {"open": float("nan")})
            lines.append(f"{label} & {n['closed']:.1f} & {n['open']:.1f} & {ni['open']:.1f} & {se['closed']:.1f} & {se['open']:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex["tab_memory"] = "\n".join(lines)
    for label, d in table.items():
        print(f"D {label:<48} novel {d.get('novel', {}).get('closed', float('nan')):.1f}/{d.get('novel', {}).get('open', float('nan')):.1f}"
              f"  seen {d.get('seen', {}).get('closed', float('nan')):.1f}/{d.get('seen', {}).get('open', float('nan')):.1f}")
    for k, v in tests.items():
        cl = f"closed {v['closed_delta']:+.1f} (p {fmt_p(v['closed_p'])})  " if "closed_delta" in v else ""
        print(f"D test {k}: {cl}open {v['open_delta']:+.1f} (p {fmt_p(v['open_p'])}, n={v['n_open']})")


# ------------------------------------------------------------------------------------------- section E
def section_e(D, summ, tex, n_streams=500, pre=150, post=150):
    rng = np.random.default_rng(RNG)
    res = {}
    for s in SPLITS:
        fam, cal = D.familiarity(s)
        nc = -fam                               # image-level nonconformity
        seen_imgs, nov_imgs = np.where(~D.nov_i[s])[0], np.where(D.nov_i[s])[0]
        for rho in (0.1, 0.25, 0.5):
            for thr in (20, 100):
                fa, delay, fa_cusum, delay_cusum = 0, [], 0, []
                for _ in range(n_streams):
                    seq = list(rng.choice(seen_imgs, pre))
                    post_nov = rng.random(post) < rho
                    seq += [rng.choice(nov_imgs) if b else rng.choice(seen_imgs) for b in post_nov]
                    p = online_pvalues(-cal, nc[np.array(seq)], rng)
                    lm = mixture_martingale(p)
                    for cus, store_fa in ((False, "fa"), (True, "fa_c")):
                        t = first_alarm(lm, thr, cusum=cus)
                        if t is not None and t < pre:
                            if cus:
                                fa_cusum += 1
                            else:
                                fa += 1
                        elif t is not None:
                            (delay_cusum if cus else delay).append(t - pre)
                res[f"split{s}_rho{rho}_M{thr}"] = {
                    "false_alarm_rate": fa / n_streams, "detected": len(delay) / n_streams,
                    "median_delay": float(np.median(delay)) if delay else None,
                    "median_novel_seen_before_alarm": float(np.median(delay) * rho) if delay else None,
                    "cusum_false_alarm_rate": fa_cusum / n_streams, "cusum_detected": len(delay_cusum) / n_streams,
                    "cusum_median_delay": float(np.median(delay_cusum)) if delay_cusum else None}
                print(f"E split {s} rho {rho} M>={thr}: " + json.dumps(res[f"split{s}_rho{rho}_M{thr}"]))
    summ["E_stream"] = res


def figures(D, summ, tex=None):
    """fig_scores: unseen vs seen distributions of familiarity and of token confidence (pooled over splits);
    fig_learning: new-category open F1 vs number of expert images in the memory; fig_stream: martingale traces."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    # --- distributions
    fam_s, fam_u, conf_s, conf_u = [], [], [], []
    for s in SPLITS:
        fam, _ = D.familiarity(s)
        fam_s += list(fam[~D.nov_i[s]]); fam_u += list(fam[D.nov_i[s]])
        run = D.load(O / f"split{s}/sft_s0.jsonl")
        if run is not None:
            c = q_to_img(confidences(run["pred"], D.types)["type_aware"], D)
            conf_s += list(c[~D.nov_i[s]]); conf_u += list(c[D.nov_i[s]])
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for a, (xs, xu, t) in zip(ax, ((conf_s, conf_u, "token confidence (student)"), (fam_s, fam_u, "familiarity (case memory)"))):
        if xs:
            bins = np.linspace(min(xs + xu), max(xs + xu), 20)
            a.hist(xs, bins, density=True, alpha=0.55, label="seen", color="#1f77b4")
            a.hist(xu, bins, density=True, alpha=0.55, label="unseen", color="#d62728")
        a.set_title(t, fontsize=7); a.set_yticks([])
    ax[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(W / "fig_scores.pdf"); plt.close(fig)
    # --- learning curve
    tab = summ.get("D_memory", {}).get("table", {})
    full_n = np.mean([len({t["image"] for t in D.train if t["category"] in D.held[s]}) / len(D.held[s]) for s in SPLITS])
    fig, a = plt.subplots(figsize=(3.4, 1.9))
    drawn = False
    for pre, col, lab in (("RAFT", "#2ca02c", "RAFT + memory"), ("RAFT+CCT", "#d62728", "RAFT + CCT + memory (ours)")):
        pts = [(0, f"{pre} + seen memory"), (1, f"{pre} + 1 expert image per new category"),
               (2, f"{pre} + 2 expert images per new category"), (full_n, f"{pre} + full memory")]
        if all(lbl in tab for _, lbl in pts):
            a.plot([x for x, _ in pts], [tab[lbl]["novel"]["open"] for _, lbl in pts], "o-", color=col, label=lab)
            drawn = True
    if drawn:
        for lbl, sty in (("SFT, no memory", "--"), ("SFT retrained on all categories (plan 08)", ":")):
            if lbl in tab:
                a.axhline(tab[lbl]["novel"]["open"], ls=sty, color="gray",
                          label="SFT, no memory" if sty == "--" else "SFT retrained with the new categories")
        a.set_xlabel("expert-labelled images per new category in the memory"); a.set_ylabel("open F1, new categories")
        a.legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig(W / "fig_learning.pdf")
    plt.close(fig)
    # --- martingale traces (split 0, rho = 0.25)
    rng = np.random.default_rng(7)
    fam, cal = D.familiarity(0)
    seen_imgs, nov_imgs = np.where(~D.nov_i[0])[0], np.where(D.nov_i[0])[0]
    fig, a = plt.subplots(figsize=(3.4, 1.7))
    for i in range(5):
        seq = list(rng.choice(seen_imgs, 150)) + [rng.choice(nov_imgs) if rng.random() < 0.25 else rng.choice(seen_imgs) for _ in range(150)]
        lm = mixture_martingale(online_pvalues(-cal, -fam[np.array(seq)], rng))
        a.plot(np.arange(1, 301), lm / np.log(10), lw=0.8)
    a.axvline(150, color="k", lw=0.6, ls=":"); a.axhline(np.log10(100), color="r", lw=0.6, ls="--")
    a.set_xlabel("query"); a.set_ylabel(r"$\log_{10} M_t$"); fig.tight_layout(); fig.savefig(W / "fig_stream.pdf"); plt.close(fig)


def main():
    W.mkdir(parents=True, exist_ok=True)       # before the figures are saved there
    D = Data()
    summ, tex = {"view": D.view, "k": D.k}, {}
    for f in (section_a, section_b, section_c, section_d, section_e, figures):
        try:
            f(D, summ, tex)
        except Exception as e:  # noqa: BLE001 — keep going with partial results, but say so
            import traceback
            traceback.print_exc()
            summ[f.__name__ + "_error"] = repr(e)
    (W / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    for name, body in tex.items():
        (W / f"{name}.tex").write_text(body + "\n")
    print("wrote", W / "summary.json", sorted(tex))


if __name__ == "__main__":
    main()
