"""E6: latency / memory / footprint benchmark at a given precision. See --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.deploy.benchmark import main  # noqa: E402

if __name__ == "__main__":
    main()
