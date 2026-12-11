"""Plan 14, Addendum C3 analysis (cpuq): the endpoints re-tested with phi-4 judged correctness (p_correct > 0.5).

Per backbone tag (f14 = InternVL3-1B, seeds present averaged per row; f14_q3b = Qwen2.5-VL-3B):
  naming  novel / seen images, `full` memory, folds pooled: SFT, SFT + raw cases, SFT + candidates, CanDx rho 0, CanDx,
          memory top-1; tests primary (CanDx vs SFT + raw), renaming (rho 0.5 vs 0), CanDx vs memory top-1
  vqa     open questions of novel categories, folds pooled: SFT, SFT + raw, CanDx rho 0, CanDx, retrained (full-setting
          SFT, mean of seeds); tests CanDx vs SFT + raw, parity (CanDx vs retrained), renaming; full setting CanDx vs SFT
  agreement of the judge with the paper's rule (max official F1 >= 0.5 against the gold names) on naming rows
Writes <F14_JUDGE>/summary.json and tab_judge.tex; prints everything (redirect to judge_analysis.txt).
Environment: F14_IN (default .), F14_JUDGE (default <F14_IN>/outputs/f14_judge), F14_DATA (default ~/data/agri_llava).
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from paper_numbers import N_BOOT, RNG_SEED, fmt_p, paired_p  # noqa: E402

IN = Path(os.environ.get("F14_IN", "."))
J = Path(os.environ.get("F14_JUDGE", IN / "outputs/f14_judge"))
C = IN / "cache/f14"
DATA = Path(os.environ.get("F14_DATA", "~/data/agri_llava")).expanduser()
TAGS = {"f14": "InternVL3-1B", "f14_q3b": "Qwen2.5-VL-3B", "f14_i2b": "InternVL3-2B"}
NAMING = [("SFT", "sft", "items_none"), ("SFT + raw cases", "sft", "items_full_raw"),
          ("SFT + candidates", "sft", "items_full_candx"), ("CanDx rho=0", "candx0", "items_full_candx"),
          ("CanDx", "candx", "items_full_candx")]
VQA = [("SFT", "sft", "vqa_none"), ("SFT + raw cases", "sft", "vqa_full_raw"),
       ("CanDx rho=0", "candx0", "vqa_full_candx"), ("CanDx", "candx", "vqa_full_candx")]


def jl(path):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def judged(path) -> dict:
    rows = jl(path)
    return {} if rows is None else {r["id"]: float(r["p_correct"] > 0.5) for r in rows}


def seed_mean(files: list) -> dict:
    """{id: judged correctness averaged over the seed files} on the ids every file has."""
    runs = [judged(f) for f in files]
    runs = [r for r in runs if r]
    if not runs:
        return {}
    common = set(runs[0]).intersection(*runs[1:])
    return {i: float(np.mean([r[i] for r in runs])) for i in common}


def boot_ci(d: np.ndarray) -> list:
    rng = np.random.default_rng(RNG_SEED)
    b = d[rng.integers(0, d.size, (N_BOOT, d.size))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def paired(a: dict, b: dict):
    keys = [k for k in a if k in b]
    if not keys:
        return None
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    return {"n": len(keys), "a": 100 * float(x.mean()), "b": 100 * float(y.mean()), "diff": 100 * float((x - y).mean()),
            "ci": boot_ci(100 * (x - y)), "p": paired_p(x, y)}


def acc(d: dict):
    return None if not d else {"acc": 100 * float(np.mean(list(d.values()))), "n": len(d)}


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    folds = json.loads((IN / "outputs/f14/folds.json").read_text())["folds"]
    items = {f"fold{k}": {r["item_id"]: r for r in (jl(C / f"items_fold{k}.jsonl") or [])} for k in range(len(folds))}
    S = {"controls": {}, "naming": {}, "vqa": {}, "agreement": {}}
    print("== C3. phi-4 judge (p_correct > 0.5) ==")
    for f in sorted(glob.glob(str(J / "controls/*.judge.jsonl"))):
        d = judged(f)
        S["controls"][Path(f).name.split(".")[0]] = acc(d)
        print(f"  control {Path(f).name.split('.')[0]:<16} {100 * np.mean(list(d.values())):.1f}% (n {len(d)})")
    # memory top-1, pooled per fold
    mem = {}
    for s in items:
        for i, v in judged(J / "memtop1" / s / "items_full.judge.jsonl").items():
            mem[(s, i)] = v
    # questions
    gt = None
    qf, af = DATA / "vqa/agri_llava_vqa_test_question.jsonl", DATA / "vqa/agri_llava_vqa_test_answer.json"
    if qf.exists() and af.exists():
        sys.path.insert(0, str(HERE.parents[1] / "src"))
        from agrivlm.data import load_vqa_bench
        gt = {g["question_id"]: g for g in load_vqa_bench(qf, af)}
    for tag, label in TAGS.items():
        root = J / tag
        if not root.exists():
            print(f"  [skip] {tag}: no judge files")
            continue
        # ---- naming
        N = {}
        for lab, model, ctx in NAMING:
            d = {}
            for s in items:
                for i, v in seed_mean(sorted(glob.glob(str(root / s / f"{model}_s[0-9]_{ctx}.judge.jsonl")))).items():
                    d[(s, i)] = v
            if d:
                N[lab] = d
        N["Memory top-1"] = mem
        res = {}
        for role in ("novel", "seen"):
            sel = {k for s in items for k in [(s, i) for i, r in items[s].items() if r.get("role") == role]}
            R = {lab: {k: v for k, v in d.items() if k in sel} for lab, d in N.items()}
            res[role] = {"acc": {lab: acc(d) for lab, d in R.items() if d}, "tests": {}}
            for name, a, b in (("primary", "CanDx", "SFT + raw cases"), ("rename", "CanDx", "CanDx rho=0"),
                               ("top", "CanDx", "Memory top-1"), ("cand", "CanDx", "SFT + candidates")):
                if R.get(a) and R.get(b):
                    res[role]["tests"][name] = {"a": a, "b": b, **paired(R[a], R[b])}
            print(f"  {label} naming {role:<5} " + "  ".join(f"{k} {v['acc']:.1f}" for k, v in res[role]["acc"].items() if v))
            for name, t in res[role]["tests"].items():
                print(f"    test {name:<8} {t['diff']:+.1f} [{t['ci'][0]:+.1f}, {t['ci'][1]:+.1f}] p {fmt_p(t['p'])} (n {t['n']})")
        S["naming"][tag] = res
        # ---- agreement with the F1 rule on naming rows (every judged naming file, raw rows)
        try:
            sys.path.insert(0, str(HERE.parents[1] / "src"))
            from agrivlm.monitor.differential import max_f1
            names = json.loads((C / "names.json").read_text())
            gold = names.get("gold", {})
            jv, fv = [], []
            for f in sorted(glob.glob(str(root / "fold[0-9]" / "*_items_*.judge.jsonl"))):
                s = Path(f).parent.name
                pred = jl(IN / "outputs" / tag / s / Path(f).name.replace(".judge.jsonl", ".jsonl")) or []
                pm = {r["item_id"]: r for r in pred}
                for i, v in judged(f).items():
                    if i in pm:
                        cat = pm[i]["category"]
                        jv.append(v)
                        fv.append(float(max_f1(pm[i].get("answer", ""), gold.get(cat) or [cat.replace("_", " ")]) >= 0.5))
            if jv:
                jv, fv = np.array(jv), np.array(fv)
                S["agreement"][tag] = {"n": int(jv.size), "agree": 100 * float((jv == fv).mean()), "kappa": kappa(jv, fv),
                                       "judge_yes": 100 * float(jv.mean()), "f1_yes": 100 * float(fv.mean())}
                a_ = S["agreement"][tag]
                print(f"  {label} naming agreement with F1>=0.5: {a_['agree']:.1f}% (kappa {a_['kappa']:.2f}; judge yes "
                      f"{a_['judge_yes']:.1f}%, F1 yes {a_['f1_yes']:.1f}%; n {a_['n']})")
        except Exception as e:   # agreement is descriptive; never block the endpoints
            print(f"  [skip] agreement: {e}")
        # ---- VQA open questions
        if gt is None:
            print("  [skip] VQA: ground truth not found")
            continue
        V = {}
        for lab, model, ctx in VQA:
            d = {}
            for k, s in enumerate(items):
                held = set(folds[k])
                for q, v in seed_mean(sorted(glob.glob(str(root / s / f"{model}_s[0-9]_{ctx}.judge.jsonl")))).items():
                    if gt[q]["category"] in held:
                        d[(s, q)] = v
            if d:
                V[lab] = d
        ret = seed_mean(sorted(glob.glob(str(root / "full" / "sft_s[0-9]_vqa_none.judge.jsonl"))))
        if ret and V.get("CanDx"):
            V["Retrained (full SFT)"] = {k: ret[k[1]] for k in V["CanDx"] if k[1] in ret}
        vres = {"acc": {lab: acc(d) for lab, d in V.items()}, "tests": {}}
        for name, a, b in (("vs_raw", "CanDx", "SFT + raw cases"), ("parity", "CanDx", "Retrained (full SFT)"),
                           ("rename", "CanDx", "CanDx rho=0"), ("vs_sft", "CanDx", "SFT")):
            if V.get(a) and V.get(b):
                vres["tests"][name] = {"a": a, "b": b, **paired(V[a], V[b])}
        fc = seed_mean(sorted(glob.glob(str(root / "full" / "candx_s[0-9]_vqa_all_candx.judge.jsonl"))))
        if fc and ret:
            vres["full"] = {"CanDx": acc(fc), "SFT": acc(ret), "test": paired(fc, ret)}
        print(f"  {label} VQA novel-category open, judged: " + "  ".join(f"{k} {v['acc']:.1f}" for k, v in vres["acc"].items() if v))
        for name, t in vres["tests"].items():
            print(f"    test {name:<8} {t['diff']:+.1f} [{t['ci'][0]:+.1f}, {t['ci'][1]:+.1f}] p {fmt_p(t['p'])} (n {t['n']})")
        if "full" in vres and vres["full"]["test"]:
            t = vres["full"]["test"]
            print(f"  {label} VQA full setting open, judged: CanDx {t['a']:.1f} vs SFT {t['b']:.1f} p {fmt_p(t['p'])} (n {t['n']})")
        S["vqa"][tag] = vres
    J.mkdir(parents=True, exist_ok=True)
    (J / "summary.json").write_text(json.dumps(S, indent=1))
    # compact table: judged naming (novel) and judged VQA open (novel categories) per backbone
    lines = ["% Addendum C3: phi-4 judged correctness (%), new diseases, folds pooled (generated by judge_analysis.py)",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Backbone & \\multicolumn{3}{c}{Naming (new-disease photos)} & \\multicolumn{3}{c}{Open questions (new diseases)} \\\\",
             " & SFT + raw & CanDx & Memory top-1 & SFT + raw & CanDx & Retrained \\\\", "\\midrule"]

    def g(d, *ks):
        for k in ks:
            d = (d or {}).get(k)
        return "--" if d is None else f"{d:.1f}"
    for tag, label in TAGS.items():
        n, v = S["naming"].get(tag, {}).get("novel", {}).get("acc", {}), S["vqa"].get(tag, {}).get("acc", {})
        if n or v:
            lines.append(f"{label} & {g(n, 'SFT + raw cases', 'acc')} & {g(n, 'CanDx', 'acc')} & {g(n, 'Memory top-1', 'acc')}"
                         f" & {g(v, 'SFT + raw cases', 'acc')} & {g(v, 'CanDx', 'acc')} & {g(v, 'Retrained (full SFT)', 'acc')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (J / "tab_judge.tex").write_text("\n".join(lines))
    print(f"  wrote {J / 'summary.json'} and {J / 'tab_judge.tex'}")


if __name__ == "__main__":
    main()
