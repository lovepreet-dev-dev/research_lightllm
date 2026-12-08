# Plan 13 (cpuq): download DINOv2 base/large (internet) and add their views to cache/f13/emb_vqa.npz, then re-run
# the training-data-only encoder selection with the extra candidates.
set -euo pipefail
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as d; [d(m, allow_patterns=['*.json','*.safetensors','*.txt']) for m in ('facebook/dinov2-base','facebook/dinov2-large')]"
python future/13_monitor/explore.py --stage extra --emb cache/f13/emb_vqa.npz --limit 4
python future/13_monitor/explore.py --stage extra --emb cache/f13/emb_vqa.npz
python future/13_monitor/select_view.py
