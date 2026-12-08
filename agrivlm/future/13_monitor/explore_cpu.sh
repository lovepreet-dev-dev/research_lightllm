# Plan 13 step 0, cpuq fallback (same outputs as explore.sh; whichever finishes first is used).
set -euo pipefail
mkdir -p cache/f13 outputs/f13
python future/13_monitor/explore.py --stage embed --device cpu --limit 4 --emb cache/f13/smoke_cpu.npz && rm -f cache/f13/smoke_cpu.npz
[ -s cache/f13/emb_vqa.npz ] || { python future/13_monitor/explore.py --stage embed --device cpu --emb cache/f13/emb_vqa_cpu.tmp.npz && mv cache/f13/emb_vqa_cpu.tmp.npz cache/f13/emb_vqa.npz; }
python future/13_monitor/explore.py --stage analyse --emb cache/f13/emb_vqa.npz --out outputs/f13/explore.json
