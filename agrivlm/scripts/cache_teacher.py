"""E3: cache the teacher's top-k log-probabilities on training answers. See --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.distill.build_cache import main  # noqa: E402

if __name__ == "__main__":
    main()
