# cpuq: cache the judge model (weights only).
set -euo pipefail
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_PROGRESS_BARS=1
python -c "from huggingface_hub import snapshot_download as s; print(s('microsoft/phi-4', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','*.py']))"
du -sh $HF_HOME
