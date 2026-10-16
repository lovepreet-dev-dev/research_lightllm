"""E1/E4/E6: generate answers with confidences for a split and score them. See --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.infer.predict import main  # noqa: E402

if __name__ == "__main__":
    main()
