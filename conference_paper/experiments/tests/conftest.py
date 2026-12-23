"""Make the experiment modules importable. Run on the HPC (jobs/tests.sh); no model and no GPU are needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
