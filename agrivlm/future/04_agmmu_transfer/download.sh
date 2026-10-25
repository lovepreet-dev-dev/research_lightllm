# cpuq: fetch the AgMMU evaluation file + image archive, extract only evaluation images, delete archive.
set -euo pipefail
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_PROGRESS_BARS=1
D=$HOME/data/agmmu; mkdir -p $D
python - <<PY
from huggingface_hub import hf_hub_download
for f in ["agmmu_e_filtered_hf1.json", "README.md"]:
    print(hf_hub_download("AgMMU/AgMMU_v1", f, repo_type="dataset", local_dir="$D"))
PY
python - <<PY > $D/patterns.txt
import json, sys
d = json.load(open("$D/agmmu_e_filtered_hf1.json"))
print(len(d), "questions,", sum(len(q["images"]) for q in d), "image refs", file=sys.stderr)
for q in d:
    for p in q["images"]:
        print("*" + p.lstrip("./"))
PY
if [ "$(find $D/images $D/copied_images -type f 2>/dev/null | wc -l)" -lt "$(wc -l < $D/patterns.txt)" ]; then
  [ -f $D/images.tar.gz ] || python -c "from huggingface_hub import hf_hub_download as h; print(h('AgMMU/AgMMU_v1', 'images.tar.gz', repo_type='dataset', local_dir='$D'))"
  (tar -tzf $D/images.tar.gz | head -3) || true
  tar -xzf $D/images.tar.gz -C $D --wildcards -T $D/patterns.txt || echo "tar reported missing members (checked below)"
fi
echo "extracted $(find $D/images $D/copied_images -type f 2>/dev/null | wc -l) of $(wc -l < $D/patterns.txt) evaluation images"
rm -f $D/images.tar.gz; rm -rf $D/.cache
du -sh $D
