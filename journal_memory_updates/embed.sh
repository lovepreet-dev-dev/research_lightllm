#!/bin/bash
set -euo pipefail
export PYTHONPATH="$HOME/agrivlm/src"
cd "$HOME/journal_memory_updates"
export HF_HOME="$PWD/private/hf" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$PWD/private/torch" XDG_CACHE_HOME="$PWD/private/cache"
python embed.py "${ENCODER:-student}"
