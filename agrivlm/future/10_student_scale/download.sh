# cpuq (has internet): fetch InternVL3-2B-hf and check its tokenizer matches the teacher's on the shared ids.
set -euo pipefail
export HF_HUB_OFFLINE=0
python - <<'PY'
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
p = snapshot_download("OpenGVLab/InternVL3-2B-hf", allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.model", "*.jinja"])
print("downloaded", p)
s = AutoTokenizer.from_pretrained("OpenGVLab/InternVL3-2B-hf"); t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
s1 = AutoTokenizer.from_pretrained("OpenGVLab/InternVL3-1B-hf")
n = 151_665
bad = [i for i in range(n) if s.convert_ids_to_tokens(i) != t.convert_ids_to_tokens(i)]
print("2B vocab", len(s), "| ids differing from teacher in 0..151664:", len(bad), bad[:5])
print("2B tokenizer == 1B tokenizer on all ids:", all(s.convert_ids_to_tokens(i) == s1.convert_ids_to_tokens(i) for i in range(len(s1))))
assert not bad
PY
