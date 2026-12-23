# Rebuild the VQA-Bench embeddings and contexts in new folders, compare them with the archive, then write the contexts of
# experiments A-D (cpuq, about 1 h). Stops with an error if the rebuilt lists differ from the archived ones.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
E=../conference_paper/experiments; C=cache/conf
python $E/embed_photos.py vqa
python future/14_candx/candidates.py --device cpu --emb $C/emb_vqa.npz --text-cache-ro $C/text_emb.npz \
  --cache-dir $C --out-dir outputs/conf/rebuild
python $E/verify_rebuild.py
python $E/build_contexts.py
echo "prepared $(date)"
