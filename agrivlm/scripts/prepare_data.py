"""Build data/processed/{train,calib,test}.jsonl from the raw Agri-LLaVA downloads.

  python scripts/prepare_data.py                    # defaults: data/raw -> data/processed
  python scripts/prepare_data.py --limit 50 --out-dir data/smoke   # tiny smoke-test split
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.data.prepare import prepare  # noqa: E402
from agrivlm.utils import parse_args  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vqa-dir", default="data/raw/vqa_bench")
    ap.add_argument("--instruct-dir", default="data/raw/instruct",
                    help="empty string to skip the instruction-tuning data")
    ap.add_argument("--instruct-file", default="agri_llava_instruction_tuning.json")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--calib-fraction", type=float, default=0.1)
    ap.add_argument("--max-history", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = parse_args(ap)
    stats = prepare(args.vqa_dir, args.out_dir, args.instruct_dir or None,
                    calib_fraction=args.calib_fraction, max_history=args.max_history,
                    seed=args.seed, limit=args.limit, instruct_file=args.instruct_file)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
