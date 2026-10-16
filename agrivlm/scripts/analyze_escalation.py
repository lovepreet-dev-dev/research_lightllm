"""E5: edge->cloud escalation analysis from saved predictions (laptop). See --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.analysis.escalation import main  # noqa: E402

if __name__ == "__main__":
    main()
