"""E2: LoRA-tune the Qwen2.5-VL-7B teacher on agricultural data. See --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrivlm.train.teacher_lora import main  # noqa: E402

if __name__ == "__main__":
    main()
