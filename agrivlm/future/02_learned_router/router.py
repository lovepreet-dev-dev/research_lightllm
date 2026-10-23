"""Plan 02: learned escalation router vs the type-aware confidence heuristic (CPU only)."""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from escalation import confidences  # noqa: E402
from paper_numbers import Runs, paired_p  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402

CLOSED_START = {"is", "are", "does", "do", "can", "has", "have", "was", "were", "will", "did", "could", "should"}
KEYWORDS = ["name", "scientific", "cause", "symptom", "how", "prevent", "control", "temperature", "life",
            "color", "colour", "where", "when", "which", "stage", "host", "insect", "disease"]
RATES = [round(r, 2) for r in np.arange(0, 1.0001, 0.05)]


def features(pred: dict, question: str) -> list[float]:
    lp = np.array(pred["token_logprobs"]); ent = np.array(pred["token_entropies"])
    words = re.findall(r"[a-z]+", question.lower())
    closed = float(bool(words) and words[0] in CLOSED_START)
    py, pn = np.exp(pred["logp_yes"]), np.exp(pred["logp_no"])
    margin = abs(pred["logp_yes"] - pred["logp_no"])
    return [np.exp(lp.mean()), np.exp(lp.min()), lp.mean(), lp.min(), ent.mean(), ent.max(),
            pred["logp_yes"], pred["logp_no"], margin, py + pn, np.log1p(pred["n_tokens"]), closed,
            closed * margin, (1 - closed) * lp.mean()] + [float(k in words) for k in KEYWORDS]


def fit_logistic(X, y, lam=1.0, iters=50):
    Xb = np.c_[np.ones(len(X)), X]; w = np.zeros(Xb.shape[1]); R = lam * np.eye(Xb.shape[1]); R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, Xb.T @ (p - y) + R @ w)
    return lambda Z: 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(Z)), Z] @ w, -30, 30)))


def fit_ridge(X, y, lam=10.0):
    Xb = np.c_[np.ones(len(X)), X]; R = lam * np.eye(Xb.shape[1]); R[0, 0] = 0
    w = np.linalg.solve(Xb.T @ Xb + R, Xb.T @ y)
    return lambda Z: np.c_[np.ones(len(Z)), Z] @ w


def cascade(order_score, s, t, rate):
    esc = np.zeros(len(s), bool); esc[np.argsort(-order_score, kind="stable")[: round(rate * len(s))]] = True
    return np.where(esc, t, s)


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    R = Runs(gt)
    teacher = R.load("outputs/e2/teacher.jsonl")[0]["score"]
    types = [g["answer_type"] for g in gt]
    imgs = np.array([g["image"] for g in gt]); uimg = sorted(set(imgs))
    q_closed = np.array([features({"token_logprobs": [0.0], "token_entropies": [0.0], "logp_yes": 0, "logp_no": 0,
                                   "n_tokens": 1}, g["question"])[11] for g in gt])
    agree = float((q_closed == (np.array(types) == "CLOSED")).mean())
    out = {"closed_flag_agreement_with_gt_type": agree, "students": {}}
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for fam, pat in (("sft", "outputs/e4/sft_s[0-9].jsonl"), ("ours", "outputs/e4c/gkd_rkl_cb_s[0-9].jsonl")):
        runs = R.load(pat)
        curves = {k: [] for k in ("heuristic", "logistic", "ridge")}
        sys_items = {k: {r: [] for r in (0.1, 0.2, 0.3)} for k in curves}
        for run in runs:
            s = run["score"]
            X = np.array([features(p, g["question"]) for p, g in zip(run["pred"], gt)])
            mu, sd = X.mean(0), X.std(0) + 1e-8; X = (X - mu) / sd
            heur = -confidences(run["pred"], types)["type_aware"]          # low confidence first
            y_bin, y_gain = (teacher > s).astype(float), teacher - s
            for rep in range(20):
                rng = np.random.default_rng(rep); perm = rng.permutation(uimg)
                fold = {im: i % 5 for i, im in enumerate(perm)}; f = np.array([fold[i] for i in imgs])
                p_log, p_rid = np.zeros(len(s)), np.zeros(len(s))
                for k in range(5):
                    tr, te = f != k, f == k
                    p_log[te] = fit_logistic(X[tr], y_bin[tr])(X[te])
                    p_rid[te] = fit_ridge(X[tr], y_gain[tr])(X[te])
                for name, sc in (("heuristic", heur), ("logistic", p_log), ("ridge", p_rid)):
                    curves[name].append([cascade(sc, s, teacher, r).mean() for r in RATES])
                    for r in (0.1, 0.2, 0.3):
                        sys_items[name][r].append(cascade(sc, s, teacher, r))
        res = {}
        for name in curves:
            res[name] = {str(r): 100 * float(np.mean(sys_items[name][r])) for r in (0.1, 0.2, 0.3)}
        res["p_logistic_vs_heuristic"] = {str(r): paired_p(np.mean(sys_items["logistic"][r], 0), np.mean(sys_items["heuristic"][r], 0))
                                          for r in (0.1, 0.2, 0.3)}
        res["p_logistic_vs_teacher"] = {str(r): paired_p(np.mean(sys_items["logistic"][r], 0), teacher) for r in (0.1, 0.2, 0.3)}
        res["student"] = 100 * float(np.mean([r_["score"].mean() for r_ in runs])); res["teacher"] = 100 * float(teacher.mean())
        out["students"][fam] = res
        if fam == "ours":
            for name, sty in (("heuristic", "-s"), ("logistic", "-o"), ("ridge", "-^")):
                ax.plot(RATES, 100 * np.mean(curves[name], 0), sty, ms=2.5, label=name)
            ax.axhline(100 * teacher.mean(), color="tab:red", lw=0.8, label="teacher only")
    ax.set_xlabel("fraction escalated"); ax.set_ylabel("VQA score (%)"); ax.legend(fontsize=6); ax.grid(alpha=0.3)
    od = Path("outputs/f02"); od.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(od / "fig_router.pdf")
    rows = ["\\begin{tabular}{llcccc}", "\\toprule", "Student & Router & 10\\% & 20\\% & 30\\% & $p$ vs.\\ heuristic (30\\%) \\\\", "\\midrule"]
    for fam, lab in (("sft", "SFT"), ("ours", "On-policy KD")):
        r = out["students"][fam]
        for i, name in enumerate(("heuristic", "logistic", "ridge")):
            p = f"{r['p_logistic_vs_heuristic']['0.3']:.3f}" if name == "logistic" else ""
            rows.append(f"{lab if i == 0 else ''} & {name} & {r[name]['0.1']:.1f} & {r[name]['0.2']:.1f} & {r[name]['0.3']:.1f} & {p} \\\\")
        rows.append("\\midrule" if fam == "sft" else "\\bottomrule")
    rows.append("\\end{tabular}")
    (od / "tab_router.tex").write_text("\n".join(rows) + "\n")
    (od / "router.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
