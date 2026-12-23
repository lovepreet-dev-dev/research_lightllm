"""Image and question embeddings (CPU, float32). The lost DINOv2 originals were made the same way; small numerical
differences of the CLIP ones are possible, which is why verify_rebuild.py compares the resulting lists.

  python embed_photos.py vqa         rebuild for VQA-Bench: cache/conf/emb_vqa.npz and cache/conf/text_emb.npz
  python embed_photos.py plantwild   the photos chosen by plantwild_prepare.py: cache/conf_pw/{emb,text_emb}.npz

The npz files have the keys paths, clip and dinov2_l_cls, as expected by future/14_candx/candidates.py.
"""
import sys

import numpy as np
import torch

from common import CACHE, candidates_module, explore_module, read_jsonl


def embed(paths: list[str], out) -> None:
    ex = explore_module()
    clip = ex.embed_clip(paths, "cpu", bs=16, dtype=torch.float32)
    print("CLIP done", clip.shape, flush=True)
    dino, _ = ex.embed_dinov2(paths, "cpu", "facebook/dinov2-large", bs=16)
    print("DINOv2 done", dino.shape, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    np.savez(tmp, paths=np.array(paths, dtype=object), clip=clip, dinov2_l_cls=dino)
    tmp.replace(out)


def main() -> None:
    cand = candidates_module()
    if sys.argv[1:] == ["vqa"]:
        train, test, paths = explore_module().vqa_sets()
        folder, name = CACHE, "emb_vqa.npz"
        texts = [r["question"] for r in [*train, *test]] + [cand.CANON_Q]
    elif sys.argv[1:] == ["plantwild"]:
        folder, name = CACHE.with_name("conf_pw"), "emb.npz"
        turns, items = read_jsonl(folder / "turns.jsonl"), read_jsonl(folder / "items.jsonl")
        paths = sorted({r["image_path"] for r in [*turns, *items]})
        texts = [r["question"] for r in [*turns, *items]]
    else:
        raise SystemExit(__doc__)
    if not (folder / name).exists():
        embed(paths, folder / name)
    cand.mr13.text_embeddings(texts, folder / "text_emb.npz", "cpu")
    print("embeddings ready:", len(paths), "photos,", len(set(texts)), "questions")


if __name__ == "__main__":
    main()
