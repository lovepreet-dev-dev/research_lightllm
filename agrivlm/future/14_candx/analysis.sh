set -euo pipefail
# plan 14 analysis (cpuq). Test runs: F14_IN=<mock root> F14_WRITE=<out> F14_DATA=<mock data> bash future/14_candx/analysis.sh
python future/14_candx/analysis.py
