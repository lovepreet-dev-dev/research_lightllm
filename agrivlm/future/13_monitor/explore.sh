# Plan 13 step 0 (workq, ~10 min): embeddings smoke test, full embeddings, then the CPU analysis.
set -euo pipefail
mkdir -p cache/f13 outputs/f13
python future/13_monitor/explore.py --stage embed --limit 8 --emb cache/f13/smoke.npz && rm -f cache/f13/smoke.npz
[ -s cache/f13/emb_vqa.npz ] || python future/13_monitor/explore.py --stage embed --emb cache/f13/emb_vqa.npz
python future/13_monitor/explore.py --stage analyse --emb cache/f13/emb_vqa.npz --out outputs/f13/explore.json
