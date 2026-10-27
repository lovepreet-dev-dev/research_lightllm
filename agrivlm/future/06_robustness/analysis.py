"""Plan 06 analysis: LoRA vs full FT vs WiSE-FT (3 seeds, two benchmarks) and the final edge-cloud system."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from escalation import confidences  # noqa: E402
from paper_numbers import Runs, paired_p  # noqa: E402

from agrivlm.data import load_vqa_bench  # noqa: E402

O = Path("outputs/f06")


def agm(path):
    rows = [json.loads(l) for l in open(path)]
    return np.array([r["correct"] for r in rows], float), np.array([r["conf"] for r in rows])


def ms(v):
    return f"{np.mean(v):.1f} $\\pm$ {np.std(v, ddof=1):.1f}"


def cascade(conf, s, t, r=0.3):
    esc = np.zeros(len(s), bool); esc[np.argsort(conf, kind="stable")[: round(r * len(s))]] = True
    return np.where(esc, t, s)


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    R = Runs(gt); closed = R.closed; types = [g["answer_type"] for g in gt]
    teacher_v = R.load("outputs/e2/teacher.jsonl")[0]["score"]
    teacher_a, _ = agm("outputs/f04/teacher.jsonl")
    out = {}

    def vqa_files(m, s, a):
        if a == 1.0:
            return {("sft", 0): "outputs/e4/sft_s0.jsonl", ("ours", 0): "outputs/e4c/gkd_rkl_cb_s0.jsonl"}.get((m, s), f"outputs/f06/{m}_s{s}.jsonl")
        return f"outputs/f06/wise/{m}_s{s}_a{a}_vqa.jsonl"

    def agm_files(m, s, a):
        if a == 1.0:
            return {("sft", 0): "outputs/f04/sft_s0.jsonl", ("ours", 0): "outputs/f04/ours_s0.jsonl"}.get((m, s), f"outputs/f06/wise/{m}_s{s}_a1_agmmu.jsonl")
        return f"outputs/f06/wise/{m}_s{s}_a{a}_agmmu.jsonl"

    zs_v = R.load("outputs/e1/zs_internvl3_1b.jsonl")[0]; zs_a, _ = agm("outputs/f04/zs_internvl3_1b.jsonl")
    wise = {}
    tab = ["\\begin{tabular}{llccc}", "\\toprule", "Student & $\\alpha$ & VQA closed & VQA open F1 & AgMMU acc. \\\\", "\\midrule"]
    for m, lab in (("sft", "SFT"), ("ours", "On-policy KD")):
        wise[m] = {}
        for i, a in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
            if a == 0.0:
                c = [100 * zs_v["score"][closed].mean()]; o = [100 * zs_v["score"][~closed].mean()]; g = [100 * zs_a.mean()]
            else:
                runs = [R.load(vqa_files(m, s, a))[0] for s in (0, 1, 2)]
                c = [100 * r["score"][closed].mean() for r in runs]; o = [100 * r["score"][~closed].mean() for r in runs]
                g = [100 * agm(agm_files(m, s, a))[0].mean() for s in (0, 1, 2)]
            wise[m][a] = {"closed": c, "open": o, "agmmu": g}
            f = (lambda v: ms(v)) if len(c) > 1 else (lambda v: f"{v[0]:.1f}")
            tab.append(f"{lab if i == 0 else ''} & {a:g} & {f(c)} & {f(o)} & {f(g)} \\\\")
        tab.append("\\midrule" if m == "sft" else "\\bottomrule")
    tab.append("\\end{tabular}")
    (O / "tab_wise3.tex").write_text("\n".join(tab) + "\n"); out["wise"] = wise

    # LoRA student vs full FT vs WiSE 0.5 (3 seeds each)
    lora_v = R.load("outputs/f06/lora_s[0-9].jsonl"); lora_a = [agm(f"outputs/f06/lora_s{s}_agmmu.jsonl")[0] for s in (0, 1, 2)]
    sft_v = [R.load(vqa_files("sft", s, 1.0))[0] for s in (0, 1, 2)]
    lt = ["\\begin{tabular}{lccc}", "\\toprule", "Student adaptation (3 seeds) & VQA closed & VQA open F1 & AgMMU acc. \\\\", "\\midrule",
          f"Zero-shot InternVL3-1B & {100 * zs_v['score'][closed].mean():.1f} & {100 * zs_v['score'][~closed].mean():.1f} & {100 * zs_a.mean():.1f} \\\\",
          f"LoRA (r = 64) & {ms([100 * r['score'][closed].mean() for r in lora_v])} & {ms([100 * r['score'][~closed].mean() for r in lora_v])} & {ms([100 * a.mean() for a in lora_a])} \\\\",
          f"Full fine-tuning (SFT) & {ms(wise['sft'][1.0]['closed'])} & {ms(wise['sft'][1.0]['open'])} & {ms(wise['sft'][1.0]['agmmu'])} \\\\",
          f"Full FT + WiSE-FT ($\\alpha$ = 0.5) & {ms(wise['sft'][0.5]['closed'])} & {ms(wise['sft'][0.5]['open'])} & {ms(wise['sft'][0.5]['agmmu'])} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    (O / "tab_lora.tex").write_text("\n".join(lt) + "\n")
    lora_avg = np.mean([r["score"] for r in lora_v], 0); sft_avg = np.mean([r["score"] for r in sft_v], 0)
    out["lora"] = {"closed": [100 * r["score"][closed].mean() for r in lora_v], "open": [100 * r["score"][~closed].mean() for r in lora_v],
                   "agmmu": [100 * a.mean() for a in lora_a],
                   "p_vs_sft_closed": paired_p(lora_avg[closed], sft_avg[closed]), "p_vs_sft_open": paired_p(lora_avg[~closed], sft_avg[~closed])}

    # Final system: WiSE (alpha 0.5) on-policy KD student at the edge + 30% escalation to the LoRA teacher
    sysv, sysa, edgev, edgea = [], [], [], []
    for s in (0, 1, 2):
        rv = R.load(vqa_files("ours", s, 0.5))[0]
        sysv.append(cascade(confidences(rv["pred"], types)["type_aware"], rv["score"], teacher_v)); edgev.append(rv["score"])
        ca, cc = agm(agm_files("ours", s, 0.5))
        sysa.append(cascade(cc, ca, teacher_a)); edgea.append(ca)
    sv, sa, ev, ea = (np.mean(x, 0) for x in (sysv, sysa, edgev, edgea))
    out["system"] = {"vqa": {"edge": 100 * ev.mean(), "system30": 100 * sv.mean(), "teacher": 100 * teacher_v.mean(), "p_vs_teacher": paired_p(sv, teacher_v)},
                     "agmmu": {"edge": 100 * ea.mean(), "system30": 100 * sa.mean(), "teacher": 100 * teacher_a.mean(), "p_vs_teacher": paired_p(sa, teacher_a)}}
    st = ["\\begin{tabular}{lccc}", "\\toprule", "Benchmark & Edge only (WiSE-FT student) & Edge + 30\\% escalation & Cloud teacher only \\\\", "\\midrule"]
    for k, lab in (("vqa", "VQA-Bench (VQA score)"), ("agmmu", "AgMMU (accuracy)")):
        d = out["system"][k]
        st.append(f"{lab} & {d['edge']:.1f} & {d['system30']:.1f} ($p$ = {d['p_vs_teacher']:.2f} vs.\\ teacher) & {d['teacher']:.1f} \\\\")
    st += ["\\bottomrule", "\\end{tabular}"]
    (O / "tab_system.tex").write_text("\n".join(st) + "\n")
    (O / "robustness.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(tab)); print("\n".join(lt)); print("\n".join(st))


if __name__ == "__main__":
    main()
