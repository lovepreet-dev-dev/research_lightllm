"""Every number, table and figure in the paper, computed from the prediction files (CPU only).

  python scripts/paper_numbers.py --out paper/generated

Writes LaTeX tables (tab_*.tex), figures (fig_*.pdf), ``numbers.tex`` (macros used in the text)
and ``numbers.json``. Statistics: mean ± sample sd over seeds; 95% CIs and p-values from paired
bootstrap over test questions (10k resamples) on seed-averaged per-question scores.
"""
import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from escalation import confidences  # noqa: E402

from agrivlm.data import build_train_pairs, category_counts, load_vqa_bench  # noqa: E402
from agrivlm.eval.agri_vqa import load_predictions, score_official  # noqa: E402
from agrivlm.eval.selective import (aurc, auroc, cascade_curve, oracle_cascade_curve,  # noqa: E402
                                    random_cascade_curve, risk_coverage)
from agrivlm.routing import calibrate_threshold, route  # noqa: E402

RNG_SEED = 0
N_BOOT = 10_000


def boot(d: np.ndarray, rng) -> np.ndarray:
    return d[rng.integers(0, d.size, (N_BOOT, d.size))].mean(1)


def ci(x: np.ndarray) -> tuple[float, float]:
    b = boot(x, np.random.default_rng(RNG_SEED))
    return tuple(np.percentile(b, [2.5, 97.5]))


def paired_p(a: np.ndarray, b: np.ndarray) -> float:
    bs = boot(a - b, np.random.default_rng(RNG_SEED))
    return float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray, n_perm: int = 10_000) -> tuple[float, float]:
    """Spearman rank correlation with a two-sided permutation p-value."""
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(RNG_SEED)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return rho, float((np.abs(perm) >= abs(rho)).mean())


class Runs:
    """Per-question official scores for every prediction file of a run family."""

    def __init__(self, gt: list[dict]):
        self.gt = gt
        self.closed = np.array([g["answer_type"] == "CLOSED" for g in gt])

    def load(self, pattern: str) -> list[dict]:
        files = sorted(f for f in glob.glob(pattern) if not f.endswith(".long.jsonl"))
        out = []
        for f in files:
            pred = load_predictions(f)
            if len(pred) != len(self.gt):
                raise ValueError(f"{f}: {len(pred)} predictions for {len(self.gt)} questions")
            s = np.array([i["score"] for i in score_official(self.gt, pred)[1]])
            out.append({"file": f, "pred": pred, "score": s})
        if not out:
            raise FileNotFoundError(pattern)
        return out

    def metrics(self, runs: list[dict], mask=None) -> dict:
        m = np.ones(len(self.gt), bool) if mask is None else mask
        c = [100 * r["score"][self.closed & m].mean() for r in runs]
        o = [100 * r["score"][~self.closed & m].mean() for r in runs]
        avg = np.mean([r["score"] for r in runs], 0)
        return {"closed": c, "open": o, "avg_item": avg, "n": len(runs),
                "closed_ci": ci(100 * avg[self.closed & m]), "open_ci": ci(100 * avg[~self.closed & m])}


def ms(v: list[float]) -> str:
    return f"{np.mean(v):.1f} $\\pm$ {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/generated")
    ap.add_argument("--data", default="~/data/agri_llava")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = Path(a.data).expanduser()
    gt = load_vqa_bench(root / "vqa/agri_llava_vqa_test_question.jsonl", root / "vqa/agri_llava_vqa_test_answer.json")
    held = set(json.loads((root / "heldout_categories.json").read_text()))
    cats = np.array([g["category"] for g in gt])
    unseen = np.isin(cats, list(held))
    R = Runs(gt)
    closed = R.closed
    num: dict = {}

    # ---------------- Table: main results ----------------
    fam = {
        "zs1b": "outputs/e1/zs_internvl3_1b.jsonl", "zs3b": "outputs/e1/zs_qwen25vl_3b.jsonl",
        "zs7b": "outputs/e1/zs_qwen25vl_7b.jsonl", "teacher": "outputs/e2/teacher.jsonl",
        "sft": "outputs/e4/sft_s[0-9].jsonl", "sft_cb": "outputs/e4/sft_cb_s[0-9].jsonl",
        "sft_2x": "outputs/e4c/sft_2x_s[0-9].jsonl",
        "fkl": "outputs/e4/fkl_s[0-9].jsonl", "fkl_cb": "outputs/e4/fkl_cb_s[0-9].jsonl",
        "rkl": "outputs/e4/rkl_s[0-9].jsonl", "rkl_cb": "outputs/e4/rkl_cb_s[0-9].jsonl",
        "skl": "outputs/e4/skl_s[0-9].jsonl", "skl_cb": "outputs/e4/skl_cb_s[0-9].jsonl",
        "srkl": "outputs/e4/srkl_s[0-9].jsonl", "srkl_cb": "outputs/e4/srkl_cb_s[0-9].jsonl",
        "gkd": "outputs/e4c/gkd_rkl_s[0-9].jsonl", "ours": "outputs/e4c/gkd_rkl_cb_s[0-9].jsonl",
    }
    runs = {k: R.load(v) for k, v in fam.items()}
    met = {k: R.metrics(v) for k, v in runs.items()}
    ref = met["sft"]

    def row(label, k, params, group=""):
        m = met[k]
        p = ""
        if m["n"] == 3 and k != "sft":
            pc = paired_p(m["avg_item"][closed], ref["avg_item"][closed])
            po = paired_p(m["avg_item"][~closed], ref["avg_item"][~closed])
            p = f"{fmt_p(pc)} / {fmt_p(po)}"
            num[f"p_{k}"] = {"closed": pc, "open": po}
        num[k] = {"closed": float(np.mean(m["closed"])), "open": float(np.mean(m["open"])),
                  "closed_sd": float(np.std(m["closed"], ddof=1)) if m["n"] > 1 else None,
                  "open_sd": float(np.std(m["open"], ddof=1)) if m["n"] > 1 else None,
                  "closed_ci": m["closed_ci"], "open_ci": m["open_ci"], "n": m["n"]}
        return f"{label} & {params} & {m['n']} & {ms(m['closed'])} & {ms(m['open'])} & {p} \\\\"

    lines = [
        "\\begin{tabular}{llcccc}", "\\toprule",
        "Model & Params & Seeds & Closed Acc. & Open F1 & $p$ vs.\\ SFT (closed / open) \\\\", "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Reported in prior work (same VQA-Bench test split)}} \\\\",
        "Qwen-VL-Chat~\\cite{bai2023qwenvl} & 7B & -- & 84.5 & 30.2 & \\\\",
        "Mini-Gemini~\\cite{li2024minigemini} & 2B & -- & 81.1 & 27.3 & \\\\",
        "TinyLLaVA~\\cite{zhou2024tinyllava} & 2.7B & -- & 77.5 & 22.1 & \\\\",
        "Agri-LLaVA~\\cite{wang2024agrillava} & 7B & -- & 89.3 & 30.8 & \\\\",
        "Farm-LightSeek~\\cite{jiang2025farmlightseek} & 1B & -- & 85.9 & 28.7 & \\\\", "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Zero-shot (ours, same prompt and scorer)}} \\\\",
        row("InternVL3-1B", "zs1b", "0.9B"), row("Qwen2.5-VL-3B", "zs3b", "3.8B"),
        row("Qwen2.5-VL-7B", "zs7b", "8.3B"), "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Fine-tuned (ours)}} \\\\",
        row("Teacher: Qwen2.5-VL-7B + LoRA", "teacher", "8.3B"),
        row("Student SFT (CE)", "sft", "0.9B"), row("\\quad + class-balanced (CB)", "sft_cb", "0.9B"),
        row("\\quad 2$\\times$ steps (compute control)", "sft_2x", "0.9B"), "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Student + offline token-level KD (CE + divergence on teacher-forced GT)}} \\\\",
        row("FKL", "fkl", "0.9B"), row("FKL + CB", "fkl_cb", "0.9B"),
        row("RKL", "rkl", "0.9B"), row("RKL + CB (fixed in advance)", "rkl_cb", "0.9B"),
        row("SKL", "skl", "0.9B"), row("SKL + CB", "skl_cb", "0.9B"),
        row("SRKL", "srkl", "0.9B"), row("SRKL + CB", "srkl_cb", "0.9B"), "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Student + on-policy KD (GT + student samples scored by teacher)}} \\\\",
        row("On-policy RKL", "gkd", "0.9B"), row("On-policy RKL + CB", "ours", "0.9B"),
        "\\bottomrule", "\\end{tabular}"]
    (out / "tab_main.tex").write_text("\n".join(lines) + "\n")

    # ---------------- Table: held-out categories (E4b) ----------------
    hruns = {"teacher_ho": R.load("outputs/e4b/teacher.jsonl"), "sft_ho": R.load("outputs/e4b/sft_s[0-9].jsonl"),
             "ours_ho": R.load("outputs/e4b/gkd_rkl_cb_s[0-9].jsonl")}
    hl = ["\\begin{tabular}{lccccc}", "\\toprule",
          " & & \\multicolumn{2}{c}{Seen categories} & \\multicolumn{2}{c}{Held-out categories} \\\\",
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
          "Model & Seeds & Closed & Open F1 & Closed & Open F1 \\\\", "\\midrule"]
    hnum = {}
    for k, label in [("teacher_ho", "Teacher (LoRA, held-out)"), ("sft_ho", "Student SFT"),
                     ("ours_ho", "Student on-policy RKL + CB")]:
        ms_, mu = R.metrics(hruns[k], ~unseen), R.metrics(hruns[k], unseen)
        hnum[k] = {"seen_closed": float(np.mean(ms_["closed"])), "seen_open": float(np.mean(ms_["open"])),
                   "unseen_closed": float(np.mean(mu["closed"])), "unseen_open": float(np.mean(mu["open"])),
                   "all": R.metrics(hruns[k])}
        hl.append(f"{label} & {ms_['n']} & {ms(ms_['closed'])} & {ms(ms_['open'])} & {ms(mu['closed'])} & {ms(mu['open'])} \\\\")
    a_s, a_o = R.metrics(hruns["sft_ho"])["avg_item"], R.metrics(hruns["ours_ho"])["avg_item"]
    hp = {g: {t: paired_p(a_o[m & tm], a_s[m & tm]) for t, tm in [("closed", closed), ("open", ~closed)]}
          for g, m in [("seen", ~unseen), ("unseen", unseen), ("all", np.ones_like(unseen))]}
    hl += ["\\midrule",
           f"$p$ (ours vs.\\ SFT) & & {fmt_p(hp['seen']['closed'])} & {fmt_p(hp['seen']['open'])} & "
           f"{fmt_p(hp['unseen']['closed'])} & {fmt_p(hp['unseen']['open'])} \\\\", "\\bottomrule", "\\end{tabular}"]
    (out / "tab_heldout.tex").write_text("\n".join(hl) + "\n")
    num["heldout"] = {k: {kk: vv for kk, vv in v.items() if kk != "all"} for k, v in hnum.items()}
    for k in hnum:
        allm = hnum[k]["all"]
        num["heldout"][k].update(all_closed=float(np.mean(allm["closed"])), all_open=float(np.mean(allm["open"])))
    num["heldout"]["p"] = hp
    num["heldout"]["n_unseen_questions"] = int(unseen.sum())
    num["heldout"]["n_unseen_categories"] = len(held)

    # ---------------- Escalation (E5) ----------------
    teacher_s = runs["teacher"][0]["score"]
    types = [g["answer_type"] for g in gt]
    images = sorted({g["image"] for g in gt})
    img_of = np.array([g["image"] for g in gt])
    rates = [round(r, 2) for r in np.arange(0, 1.0001, 0.05)]
    err = {}
    curves = {}
    for k in ("sft", "ours"):
        rows_k = {name: {"aurc": [], "err_auroc": [], "unseen_auroc": []} for name in ("mean_prob", "min_prob", "entropy", "type_aware")}
        cal = {r: {"sys": [], "rand": [], "teacher": [], "rate": []} for r in (0.1, 0.2, 0.3)}
        curve = []
        sys_items_30 = []
        for run in runs[k]:
            s = run["score"]
            conf = confidences(run["pred"], types)
            for name, c in conf.items():
                rows_k[name]["aurc"].append(aurc(c, s))
                rows_k[name]["err_auroc"].append(auroc(1 - c, s < 0.5))
                rows_k[name]["unseen_auroc"].append(auroc(1 - c, unseen))
            c = conf["type_aware"]
            curve.append(cascade_curve(c, s, teacher_s, rates))
            for split in range(20):  # 20 random 50/50 image splits: calibrate on one half, test on the other
                rng = np.random.default_rng(split)
                cal_imgs = set(rng.choice(images, len(images) // 2, replace=False).tolist())
                cm = np.array([i in cal_imgs for i in img_of])
                ev = ~cm
                for r in cal:
                    esc = route(c[ev], calibrate_threshold(c[cm], r))
                    cal[r]["sys"].append(100 * np.where(esc, teacher_s[ev], s[ev]).mean())
                    cal[r]["rand"].append(100 * ((1 - esc.mean()) * s[ev].mean() + esc.mean() * teacher_s[ev].mean()))
                    cal[r]["teacher"].append(100 * teacher_s[ev].mean())
                    cal[r]["rate"].append(100 * esc.mean())
            order = np.argsort(c, kind="stable")
            esc30 = np.zeros(len(c), bool); esc30[order[: round(0.3 * len(c))]] = True
            sys_items_30.append(np.where(esc30, teacher_s, s))
        curves[k] = np.mean(curve, 0)
        sys30 = np.mean(sys_items_30, 0)
        err[k] = {"scores": {n: {m: (float(np.mean(v)), float(np.std(v, ddof=1))) for m, v in d.items()} for n, d in rows_k.items()},
                  "calibrated": {str(r): {m: (float(np.mean(v)), float(np.std(v, ddof=1))) for m, v in d.items()} for r, d in cal.items()},
                  "student_quality": 100 * float(np.mean([r_["score"].mean() for r_ in runs[k]])),
                  "sys30_vs_teacher_p": paired_p(sys30, teacher_s), "sys30": 100 * float(sys30.mean()),
                  "sys30_vs_student_p": paired_p(sys30, met[k]["avg_item"])}
    num["teacher_quality"] = 100 * float(teacher_s.mean())
    num["escalation"] = err

    el = ["\\begin{tabular}{llcccc}", "\\toprule",
          "Student & Confidence score & AURC $\\downarrow$ & Error AUROC $\\uparrow$ & Held-out-cat.\\ AUROC $\\uparrow$ \\\\", "\\midrule"]
    el[0] = "\\begin{tabular}{llccc}"
    for k, label in (("sft", "SFT"), ("ours", "On-policy RKL + CB")):
        for i, (n, nl) in enumerate([("mean_prob", "mean token prob."), ("min_prob", "min token prob."),
                                     ("entropy", "1 $-$ norm.\\ entropy"), ("type_aware", "type-aware (ours)")]):
            d = err[k]["scores"][n]
            el.append(f"{label if i == 0 else ''} & {nl} & {d['aurc'][0]:.3f} & {d['err_auroc'][0]:.3f} & {d['unseen_auroc'][0]:.3f} \\\\")
        el.append("\\midrule" if k == "sft" else "\\bottomrule")
    el.append("\\end{tabular}")
    (out / "tab_confidence.tex").write_text("\n".join(el) + "\n")

    cl = ["\\begin{tabular}{llcccc}", "\\toprule",
          "Student & Target rate & Realised rate (\\%) & Cascade & Random & Teacher only \\\\", "\\midrule"]
    for k, label in (("sft", "SFT"), ("ours", "On-policy RKL + CB")):
        for i, r in enumerate(("0.1", "0.2", "0.3")):
            d = err[k]["calibrated"][r]
            cl.append(f"{label if i == 0 else ''} & {int(float(r) * 100)}\\% & {d['rate'][0]:.1f} & "
                      f"\\textbf{{{d['sys'][0]:.1f}}} $\\pm$ {d['sys'][1]:.1f} & {d['rand'][0]:.1f} & {d['teacher'][0]:.1f} \\\\")
        cl.append("\\midrule" if k == "sft" else "\\bottomrule")
    cl.append("\\end{tabular}")
    (out / "tab_cascade.tex").write_text("\n".join(cl) + "\n")

    # ---------------- Figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    s_ours = np.mean([r_["score"] for r_ in runs["ours"]], 0)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(rates, 100 * curves["ours"], "-o", ms=2.5, label="Ours: on-policy KD student + type-aware conf.")
    ax.plot(rates, 100 * curves["sft"], "-s", ms=2.5, label="SFT student + type-aware conf.")
    ax.plot(rates, 100 * random_cascade_curve(s_ours, teacher_s, rates), "--", color="gray", label="random escalation")
    ax.plot(rates, 100 * oracle_cascade_curve(s_ours, teacher_s, rates), ":", color="black", label="oracle")
    ax.axhline(100 * teacher_s.mean(), color="tab:red", lw=0.8, label="7B teacher only")
    ax.set_xlabel("fraction of queries escalated to the cloud teacher"); ax.set_ylabel("VQA score (%)")
    ax.legend(fontsize=6, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig_cascade.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    run0 = runs["ours"][0]
    for n, c in confidences(run0["pred"], types).items():
        cov, risk = risk_coverage(c, run0["score"])
        ax.plot(100 * cov, 100 * risk, label=n.replace("_", " "))
    cov, risk = risk_coverage(run0["score"], run0["score"])
    ax.plot(100 * cov, 100 * risk, ":", color="black", label="oracle")
    ax.set_xlabel("coverage (%)"); ax.set_ylabel("risk = 1 $-$ score (%)"); ax.legend(fontsize=6); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig_risk_coverage.pdf"); plt.close(fig)

    freq = category_counts(p for p in build_train_pairs(root, ["vqa"]))
    gain = s_ours - met["sft"]["avg_item"]
    xs, ys = [], []
    for c in sorted(set(cats)):
        xs.append(freq.get(c, 0)); ys.append(100 * gain[cats == c].mean())
    rho, rho_p = spearman(np.array(xs, float), np.array(ys, float))
    num["gain_vs_freq"] = {"spearman_rho": float(rho), "p": float(rho_p)}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.scatter(xs, ys, s=8, alpha=0.7); ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("training turns of the category"); ax.set_ylabel("ours $-$ SFT (points)")
    ax.set_title(f"Spearman $\\rho$ = {rho:.2f} (p = {rho_p:.2f})", fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig_gain_vs_freq.pdf"); plt.close(fig)

    # ---------------- Low-data study (E7) ----------------
    lowdata = {}
    for f in ("0.1", "0.25", "0.5", "1.0"):
        d = "outputs/e7/f" + f if f != "1.0" else None
        pats = ({"teacher": f"{d}/teacher.jsonl", "sft": f"{d}/sft_s[0-9].jsonl", "ours": f"{d}/gkd_rkl_cb_s[0-9].jsonl"} if d else
                {"teacher": fam["teacher"], "sft": fam["sft"], "ours": fam["ours"]})
        try:
            lr = {k: R.load(v) for k, v in pats.items()}
        except FileNotFoundError:
            continue
        if len(lr["sft"]) < 3 or len(lr["ours"]) < 3:
            continue
        m = {k: R.metrics(v) for k, v in lr.items()}
        lowdata[f] = {k: {"closed": float(np.mean(v["closed"])), "open": float(np.mean(v["open"])),
                          "closed_sd": float(np.std(v["closed"], ddof=1)) if v["n"] > 1 else 0.0,
                          "open_sd": float(np.std(v["open"], ddof=1)) if v["n"] > 1 else 0.0} for k, v in m.items()}
        lowdata[f]["p"] = {t: paired_p(m["ours"]["avg_item"][tm], m["sft"]["avg_item"][tm])
                           for t, tm in (("closed", closed), ("open", ~closed))}
    num["lowdata"] = lowdata
    if lowdata:
        ll = ["\\begin{tabular}{lcccccc}", "\\toprule",
              " & \\multicolumn{2}{c}{Teacher} & \\multicolumn{2}{c}{Student SFT} & \\multicolumn{2}{c}{Student on-policy KD} \\\\",
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
              "VQA data & Closed & Open & Closed & Open & Closed & Open \\\\", "\\midrule"]
        for f, v in lowdata.items():
            star = lambda t: "$^{*}$" if v["p"][t] < 0.05 else ""
            ll.append(f"{int(float(f) * 100)}\\% & {v['teacher']['closed']:.1f} & {v['teacher']['open']:.1f} & "
                      f"{v['sft']['closed']:.1f} $\\pm$ {v['sft']['closed_sd']:.1f} & {v['sft']['open']:.1f} $\\pm$ {v['sft']['open_sd']:.1f} & "
                      f"{v['ours']['closed']:.1f}{star('closed')} $\\pm$ {v['ours']['closed_sd']:.1f} & "
                      f"{v['ours']['open']:.1f}{star('open')} $\\pm$ {v['ours']['open_sd']:.1f} \\\\")
        ll += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab_lowdata.tex").write_text("\n".join(ll) + "\n")
        xs = [100 * float(f) for f in lowdata]
        fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
        for ax, t, name in ((axes[0], "closed", "closed acc. (%)"), (axes[1], "open", "open F1")):
            for k, lab, sty in (("teacher", "teacher", ":"), ("sft", "SFT", "-s"), ("ours", "on-policy KD", "-o")):
                ys = [lowdata[f][k][t] for f in lowdata]
                es = [lowdata[f][k][f"{t}_sd"] for f in lowdata]
                ax.errorbar(xs, ys, yerr=es, fmt=sty, ms=3, capsize=2, label=lab)
            ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x in xs])
            ax.set_xlabel("% of VQA training images"); ax.set_ylabel(name); ax.grid(alpha=0.3)
        axes[1].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(out / "fig_lowdata.pdf"); plt.close(fig)

    # ---------------- Additional analyses (future plans 01-03) ----------------
    extra = []
    f01, f02, f03 = (Path("outputs/f01_test/compare.json"), Path("outputs/f02/router.json"), Path("outputs/f03/summary.json"))
    if f01.exists():
        c = json.loads(f01.read_text())
        num["f01"] = c
        extra.append(f"Student SFT, unfrozen vision encoder (val.-selected, 3 seeds) & {np.mean(c['new']['closed']):.1f} & "
                     f"{np.mean(c['new']['open']):.1f} & $p$ = {c['p_closed']:.2f} / {c['p_open']:.2f} vs.\\ SFT \\\\")
    if f02.exists():
        r = json.loads(f02.read_text())["students"]["ours"]
        num["f02"] = r
        extra.append(f"Learned router (logistic), 30\\% escalated & \\multicolumn{{2}}{{c}}{{VQA {r['logistic']['0.3']:.1f} vs.\\ {r['heuristic']['0.3']:.1f} heuristic}} & "
                     f"$p$ = {r['p_logistic_vs_heuristic']['0.3']:.2f} \\\\")
    if f03.exists():
        e = json.loads(f03.read_text())
        num["f03"] = e
        for k, lab in (("fp32_t1", "CPU FP32, 1 tile"), ("int8_t1", "CPU int8, 1 tile")):
            if k in e:
                extra.append(f"{lab} (p50 {e[k]['p50_s']:.1f}\\,s/query) & {e[k]['closed']:.1f} & {e[k]['open']:.1f} & \\\\")
    if extra:
        (out / "tab_extra.tex").write_text("\n".join(["\\begin{tabular}{lccc}", "\\toprule",
            "Variant & Closed & Open F1 & Note \\\\", "\\midrule", *extra, "\\bottomrule", "\\end{tabular}"]) + "\n")

    # ---------------- Cross-benchmark transfer: AgMMU (plan 04) and WiSE-FT (plan 05) ----------------
    agm = Path("outputs/f04/agmmu.json")
    if agm.exists():
        g = json.loads(agm.read_text())
        num["agmmu"] = g
        names = [("zs_internvl3_1b", "InternVL3-1B, zero-shot"), ("sft_s0", "Student SFT (Agri-LLaVA)"),
                 ("ours_s0", "Student on-policy KD + CB"), ("vis_s0", "Student SFT, unfrozen vision"),
                 ("zs_qwen7b", "Qwen2.5-VL-7B, zero-shot"), ("teacher", "Teacher (7B + LoRA)")]
        qt = list(next(iter(g["models"].values()))["by_qtype"])
        short = {"disease/issue identification": "Disease", "insect/pest": "Insect", "management instructions": "Manage.",
                 "species": "Species", "symptom/visual description": "Symptom"}
        al = ["\\begin{tabular}{l" + "c" * (len(qt) + 1) + "}", "\\toprule",
              "Model & All & " + " & ".join(short.get(t, t) for t in qt) + " \\\\", "\\midrule"]
        for k, lab in names:
            if k in g["models"]:
                m = g["models"][k]
                al.append(f"{lab} & {m['acc']:.1f} & " + " & ".join(f"{m['by_qtype'][t]:.1f}" for t in qt) + " \\\\")
        al += ["\\bottomrule", "\\end{tabular}"]
        (out / "tab_agmmu.tex").write_text("\n".join(al) + "\n")
    wise = Path("outputs/f05/wise.json")
    if wise.exists():
        num["wise"] = json.loads(wise.read_text())
        shutil.copy("outputs/f05/tab_wise.tex", out / "tab_wise.tex")
        shutil.copy("outputs/f05/fig_wise.pdf", out / "fig_wise.pdf")

    # ---------------- Deployment (E6) ----------------
    dep = {Path(f).stem: json.loads(Path(f).read_text()) for f in glob.glob("outputs/e6/*.json")}
    num["deploy"] = dep
    dl = ["\\begin{tabular}{llcccc}", "\\toprule",
          "Model & Hardware / precision & Peak mem.\\ (GiB) & p50 (s) & p95 (s) & tokens/s \\\\", "\\midrule"]
    for k, label, hw in [("student_bf16_gpu", "Student 0.9B", "H100 MIG 3g, BF16"),
                         ("student_4bit_gpu", "Student 0.9B", "H100 MIG 3g, NF4 4-bit"),
                         ("student_fp32_cpu4", "Student 0.9B", "4 CPU cores, FP32"),
                         ("teacher_bf16_gpu", "Teacher 8.3B", "H100 MIG 3g, BF16")]:
        if k in dep:
            x = dep[k]
            dl.append(f"{label} & {hw} & {x['peak_mem_gib']:.2f} & {x['latency_p50_s']:.3f} & {x['latency_p95_s']:.3f} & {x['tokens_per_s']:.1f} \\\\")
    dl += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_deploy.tex").write_text("\n".join(dl) + "\n")

    # ---------------- Data + compute ----------------
    st = json.loads((root / "stats.json").read_text())
    num["data"] = st
    comp = {}
    for f in glob.glob("ckpt/*/*/done.json"):
        comp[str(Path(f).parent)] = json.loads(Path(f).read_text())
    num["compute"] = comp
    for f in ("cache/e3/teacher/stats.json", "cache/e4c/teacher_on_student/stats.json"):
        if Path(f).exists():
            num[f] = json.loads(Path(f).read_text())

    # ---------------- Macros for the text ----------------
    def mac(name, v, nd=1):
        return f"\\newcommand{{\\{name}}}{{{v:.{nd}f}}}"
    e = err["ours"]["calibrated"]
    macros = [
        mac("sftClosed", num["sft"]["closed"]), mac("sftOpen", num["sft"]["open"]),
        mac("sftClosedSd", num["sft"]["closed_sd"]), mac("sftOpenSd", num["sft"]["open_sd"]),
        mac("oursClosed", num["ours"]["closed"]), mac("oursOpen", num["ours"]["open"]),
        mac("teacherClosed", num["teacher"]["closed"]), mac("teacherOpen", num["teacher"]["open"]),
        mac("rklcbClosed", num["rkl_cb"]["closed"]), mac("rklcbOpen", num["rkl_cb"]["open"]),
        mac("sftTwoOpen", num["sft_2x"]["open"]),
        mac("zsOneClosed", num["zs1b"]["closed"]), mac("zsOneOpen", num["zs1b"]["open"]),
        mac("gainOverFLS", num["sft"]["open"] - 28.7),
        mac("pOursOpen", num["p_ours"]["open"], 2), mac("pOursClosed", num["p_ours"]["closed"], 2),
        mac("pRklcbClosed", num["p_rkl_cb"]["closed"], 3),
        mac("hoSftSeenOpen", hnum["sft_ho"]["seen_open"]), mac("hoOursSeenOpen", hnum["ours_ho"]["seen_open"]),
        mac("hoSftUnseenOpen", hnum["sft_ho"]["unseen_open"]), mac("hoOursUnseenOpen", hnum["ours_ho"]["unseen_open"]),
        mac("hoSftAllClosed", num["heldout"]["sft_ho"]["all_closed"]), mac("hoOursAllClosed", num["heldout"]["ours_ho"]["all_closed"]),
        mac("hoTeacherUnseenOpen", hnum["teacher_ho"]["unseen_open"]),
        mac("teacherQuality", num["teacher_quality"]),
        mac("oursQuality", err["ours"]["student_quality"]), mac("sftQuality", err["sft"]["student_quality"]),
        mac("casTwentySys", e["0.2"]["sys"][0]), mac("casThirtySys", e["0.3"]["sys"][0]),
        mac("casThirtyRand", e["0.3"]["rand"][0]), mac("casThirtyTeacher", e["0.3"]["teacher"][0]),
        mac("casTenSys", e["0.1"]["sys"][0]), mac("casTwentyRand", e["0.2"]["rand"][0]),
        mac("sysThirty", err["ours"]["sys30"]), mac("pSysThirtyTeacher", err["ours"]["sys30_vs_teacher_p"], 2),
        mac("errAuroc", err["ours"]["scores"]["type_aware"]["err_auroc"][0], 2),
        mac("unseenAuroc", err["ours"]["scores"]["type_aware"]["unseen_auroc"][0], 2),
        mac("memStudentFour", dep["student_4bit_gpu"]["peak_mem_gib"], 2) if "student_4bit_gpu" in dep else "",
        mac("memStudent", dep["student_bf16_gpu"]["peak_mem_gib"], 2) if "student_bf16_gpu" in dep else "",
        mac("memTeacher", dep["teacher_bf16_gpu"]["peak_mem_gib"], 1) if "teacher_bf16_gpu" in dep else "",
        mac("cpuLat", dep["student_fp32_cpu4"]["latency_p50_s"], 1) if "student_fp32_cpu4" in dep else "",
        mac("topkMass", 100 * num.get("cache/e3/teacher/stats.json", {}).get("mean_topk_mass", 0)),
        f"\\newcommand{{\\nTest}}{{{st['test_questions']}}}", f"\\newcommand{{\\nTrain}}{{{st['train_pairs']}}}",
        f"\\newcommand{{\\nInstruct}}{{{st['instruct_pairs']:,}}}".replace(",", "{,}"),
        f"\\newcommand{{\\nHeldCats}}{{{len(held)}}}", f"\\newcommand{{\\nHeldQ}}{{{int(unseen.sum())}}}",
        mac("rhoGain", rho, 2),
    ]
    if "f03" in num and "fp32_t1" in num["f03"]:
        macros += [mac("cpuLatOne", num["f03"]["fp32_t1"]["p50_s"], 1), mac("cpuOneClosed", num["f03"]["fp32_t1"]["closed"]),
                   mac("cpuOneOpen", num["f03"]["fp32_t1"]["open"])]
    if "f01" in num:
        macros += [mac("visOpen", float(np.mean(num["f01"]["new"]["open"]))), mac("pVisOpen", num["f01"]["p_open"], 2)]
    if "agmmu" in num:
        gm, gc = num["agmmu"]["models"], num["agmmu"]["cascade"]["ours_s0->teacher"]
        macros += [mac("agmZs", gm["zs_internvl3_1b"]["acc"]), mac("agmSft", gm["sft_s0"]["acc"]), mac("agmOurs", gm["ours_s0"]["acc"]),
                   mac("agmVis", gm["vis_s0"]["acc"]), mac("agmZsSeven", gm["zs_qwen7b"]["acc"]), mac("agmTeacher", gm["teacher"]["acc"]),
                   mac("agmCasThirty", gc["0.3"]["cascade"]), mac("agmRandThirty", gc["0.3"]["random"]),
                   mac("agmCasHalf", gc["0.5"]["cascade"]), mac("agmRandHalf", gc["0.5"]["random"]),
                   mac("agmErrAuroc", gm["ours_s0"]["error_auroc"], 2), f"\\newcommand{{\\nAgm}}{{{num['agmmu']['n']}}}"]
    if "wise" in num:
        w = {m: {p["alpha"]: p for p in pts} for m, pts in num["wise"].items()}
        macros += [mac("wiseHalfClosed", w["ours"][0.5]["closed"]), mac("wiseHalfOpen", w["ours"][0.5]["open"]),
                   mac("wiseHalfAgm", w["ours"][0.5]["agmmu"]), mac("wiseTqClosed", w["ours"][0.75]["closed"]),
                   mac("wiseTqOpen", w["ours"][0.75]["open"]), mac("wiseTqAgm", w["ours"][0.75]["agmmu"]),
                   mac("wiseQAgm", w["ours"][0.25]["agmmu"]), mac("wiseQOpen", w["ours"][0.25]["open"])]
    if "f02" in num:
        macros += [mac("routerThirty", num["f02"]["logistic"]["0.3"]), mac("pRouter", num["f02"]["p_logistic_vs_heuristic"]["0.3"], 2)]
    (out / "numbers.tex").write_text("\n".join(m for m in macros if m) + "\n")
    (out / "numbers.json").write_text(json.dumps(num, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps({k: num[k] for k in ("sft", "ours", "teacher", "rkl_cb", "sft_2x", "p_ours", "p_rkl_cb", "heldout", "gain_vs_freq")},
                     indent=1, default=str))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "scores"} for k, v in err.items()}, indent=1))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
