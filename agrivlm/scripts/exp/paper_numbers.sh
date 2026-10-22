# cpuq: regenerate every paper number/table/figure from the prediction files.
set -euo pipefail
python scripts/paper_numbers.py --out paper/generated
