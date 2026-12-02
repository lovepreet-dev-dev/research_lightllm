"""Score the VQA-only validation runs and pick the number of epochs with the best VQA score."""
import glob
import json
import re
from pathlib import Path

import numpy as np

from agrivlm.data import load_val_rows
from agrivlm.eval.agri_vqa import load_predictions, score_official


def main() -> None:
    gt = load_val_rows("~/data/agri_llava")
    res = {}
    for f in sorted(glob.glob("outputs/f08_val/vqa_e*.jsonl")):
        items = score_official(gt, load_predictions(f))[1]
        s = np.array([i["score"] for i in items]); c = np.array([i["answer_type"] == "CLOSED" for i in items])
        res[Path(f).stem] = {"epochs": int(re.search(r"_e(\d+)$", Path(f).stem).group(1)),
                             "vqa_score": 100 * s.mean(), "closed": 100 * s[c].mean(), "open": 100 * s[~c].mean(),
                             "n": len(items)}
    best = max(res, key=lambda k: res[k]["vqa_score"])
    for k, v in res.items():
        print(f"{k:<8} VQA {v['vqa_score']:.2f}  closed {v['closed']:.2f}  open F1 {v['open']:.2f}  (n={v['n']})"
              + ("  <- best" if k == best else ""))
    Path("outputs/f08_val/best.json").write_text(json.dumps({"best_epochs": res[best]["epochs"], "results": res}, indent=1))


if __name__ == "__main__":
    main()
