# cpuq (internet): retriever for plan 12 + Qwen2.5-VL-3B (needed by paper-2 C1; was removed from the cache).
set -euo pipefail
export HF_HUB_OFFLINE=0
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["openai/clip-vit-large-patch14", "Qwen/Qwen2.5-VL-3B-Instruct"]:
    print(m, snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]))
PY
