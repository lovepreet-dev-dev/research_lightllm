"""Score predictions on Agri-LLaVA VQA-Bench (official protocol + strict variant).

  python scripts/score_vqa.py --answers agri_llava_vqa_test_answer.json --pred preds.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.eval.agri_vqa import load_answers, load_predictions, score_official, score_strict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--per-item", help="optional path to write per-item official scores (JSONL)")
    args = ap.parse_args()
    gt, pred = load_answers(args.answers), load_predictions(args.pred)
    official, items = score_official(gt, pred)
    strict, _ = score_strict(gt, pred)
    print(f"{'metric':<22}{'official':>10}{'strict':>10}")
    for k in ["closed_accuracy", "open_f1", "open_precision", "open_recall", "open_exact_match"]:
        print(f"{k:<22}{official[k]:>10.2f}{strict[k]:>10.2f}")
    print(f"n_closed={int(official['n_closed'])}  n_open={int(official['n_open'])}")
    print("base paper (Farm-LightSeek, official protocol): closed 85.9, open F1 28.7")
    if args.per_item:
        with open(args.per_item, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")


if __name__ == "__main__":
    main()
