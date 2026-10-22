set -euo pipefail
pip install --no-cache-dir "bitsandbytes>=0.45" "matplotlib>=3.8"
python -c "import bitsandbytes, matplotlib; print('bnb', bitsandbytes.__version__, 'mpl', matplotlib.__version__)"
