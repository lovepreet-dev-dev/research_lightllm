"""E4: distil the teacher into InternVL2.5-1B (ce | fkl | rkl | skl | srkl). See --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.train.student_kd import main  # noqa: E402

if __name__ == "__main__":
    main()
