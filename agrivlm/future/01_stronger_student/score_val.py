"""Print validation scores of the grid configs finished so far (does not pick a winner)."""
import glob
from pathlib import Path

import numpy as np

from agrivlm.data import load_val_rows
from agrivlm.eval.agri_vqa import load_predictions, score_official

gt = load_val_rows("~/data/agri_llava")
for f in sorted(glob.glob("outputs/f01_val/*.jsonl")):
    items = score_official(gt, load_predictions(f))[1]
    s = np.array([i["score"] for i in items]); c = np.array([i["answer_type"] == "CLOSED" for i in items])
    print(f"{Path(f).stem:<12} VQA {100 * s.mean():.2f}  closed {100 * s[c].mean():.2f}  open F1 {100 * s[~c].mean():.2f}  (n={len(items)})")
