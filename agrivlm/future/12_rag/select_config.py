"""Plan 12: score the validation RAG grid (zero-shot InternVL3-1B, never trained on validation images) and fix
the one configuration (database source, k) used for every model on the test set."""
import glob
import json
from pathlib import Path

import numpy as np

from agrivlm.data import load_val_rows
from agrivlm.eval.agri_vqa import load_predictions, score_official


def main() -> None:
    gt = load_val_rows("~/data/agri_llava")
    res = {}
    for f in sorted(glob.glob("outputs/f12_val/*.jsonl")):
        items = score_official(gt, load_predictions(f))[1]
        s = np.array([i["score"] for i in items]); c = np.array([i["answer_type"] == "CLOSED" for i in items])
        res[Path(f).stem] = {"vqa_score": 100 * s.mean(), "closed": 100 * s[c].mean(), "open": 100 * s[~c].mean(), "n": len(items)}
    best = max((k for k in res if k != "none"), key=lambda k: res[k]["vqa_score"])
    for k, v in res.items():
        print(f"{k:<14} VQA {v['vqa_score']:.2f}  closed {v['closed']:.2f}  open F1 {v['open']:.2f}  (n={v['n']})"
              + ("  <- chosen" if k == best else ""))
    Path("outputs/f12_val/best.json").write_text(json.dumps({"best": best, "results": res}, indent=1))


if __name__ == "__main__":
    main()
