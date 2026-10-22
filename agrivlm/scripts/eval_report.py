"""Score prediction files on VQA-Bench test with bootstrap 95% CIs (CPU only).

  python scripts/eval_report.py outputs/e1/*.jsonl [--heldout ~/data/agri_llava/heldout_categories.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from agrivlm.data import load_vqa_bench
from agrivlm.eval.agri_vqa import load_predictions, score_official, score_strict


def boot_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, (n, values.size))].mean(1)
    return tuple(100 * np.percentile(means, [2.5, 97.5]))


def summary(items, mask=None) -> dict:
    items = [it for k, it in enumerate(items) if mask is None or mask[k]]
    out = {}
    for kind, key, name in [("CLOSED", "hit", "closed_acc"), ("OPEN", "f1", "open_f1")]:
        v = np.array([it[key] for it in items if it["answer_type"] == kind], dtype=float)
        lo, hi = boot_ci(v)
        out[name] = (100 * v.mean() if v.size else float("nan"), lo, hi, int(v.size))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--data", default="~/data/agri_llava/vqa")
    ap.add_argument("--heldout")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    root = Path(a.data).expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    held = set(json.loads(Path(a.heldout).expanduser().read_text())) if a.heldout else None
    report = {}
    print(f"{'run':<40}{'protocol':<10}{'closed acc [95% CI]':<26}{'open F1 [95% CI]':<26}")
    for p in a.preds:
        pred = load_predictions(p)
        sub = gt[: len(pred)]
        name = Path(p).stem
        report[name] = {}
        for proto, fn in [("official", score_official), ("strict", score_strict)]:
            _, items = fn(sub, pred)
            groups = {"all": None}
            if held:
                groups["seen"] = [r["category"] not in held for r in sub]
                groups["unseen"] = [r["category"] in held for r in sub]
            for g, mask in groups.items():
                s = summary(items, mask)
                report[name][f"{proto}/{g}"] = s
                c, o = s["closed_acc"], s["open_f1"]
                print(f"{name[:39]:<40}{proto + ('/' + g if held else ''):<10}"
                      f"{c[0]:6.2f} [{c[1]:5.1f},{c[2]:5.1f}] n={c[3]:<5}"
                      f"{o[0]:6.2f} [{o[1]:5.1f},{o[2]:5.1f}] n={o[3]}")
    print("base paper (Farm-LightSeek, official): closed 85.9, open F1 28.7; Agri-LLaVA-7B open F1 30.8")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
