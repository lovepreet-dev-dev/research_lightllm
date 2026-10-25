"""Zero-shot AgMMU multiple-choice evaluation (accuracy + per-question letter probabilities).

  python scripts/eval_agmmu.py --model ckpt/e4c/gkd_rkl_cb_s0/model --out outputs/f04/ours_s0.jsonl
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data", default="~/data/agmmu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-patches", type=int, default=2, help="InternVL tiles per image (multi-image questions)")
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    from agrivlm.vlm import claim_gpu
    claim_gpu()
    from agrivlm.data import LETTERS, load_agmmu_mcq, mcq_prompt
    from agrivlm.vlm import load_image, load_vlm, mcq_letter_probs

    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True   # a few AgMMU PNGs are truncated in the public archive

    def readable(p):
        try:
            with Image.open(p) as im:
                im.convert("RGB").load()
            return True
        except Exception:
            return False

    rows = []
    for r in load_agmmu_mcq(a.data):
        r["images"] = [p for p in r["images"] if readable(p)][: a.max_images]
        if r["images"]:
            rows.append(r)
    rows = rows[: a.limit]
    print(f"{len(rows)} questions with at least one readable image")
    vlm = load_vlm(a.model, adapter=a.adapter, max_patches=a.max_patches, max_pixels=256 * 28 * 28)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    t0, hits, by_type = time.time(), 0, defaultdict(list)
    with open(str(out) + ".tmp", "w") as f:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i: i + a.batch_size]
            ims = [[load_image(p) for p in r["images"]] for r in batch]
            probs = mcq_letter_probs(vlm, [mcq_prompt(r) for r in batch], ims)
            for r, p in zip(batch, probs.tolist()):
                pred = LETTERS[max(range(4), key=lambda k: p[k])]
                ok = pred == r["answer"]
                hits += ok; by_type[r["qtype"]].append(ok)
                f.write(json.dumps({"question_id": r["question_id"], "faq_id": r["faq_id"], "qtype": r["qtype"],
                                    "answer": r["answer"], "pred": pred, "correct": int(ok), "probs": p,
                                    "conf": max(p), "n_images": len(r["images"])}) + "\n")
            if (i // a.batch_size) % 50 == 0:
                print(f"{i + len(batch)}/{len(rows)} acc so far {hits / (i + len(batch)):.3f} {time.time() - t0:.0f}s", flush=True)
    Path(str(out) + ".tmp").rename(out)
    summary = {"model": a.model, "adapter": a.adapter, "n": len(rows), "accuracy": hits / len(rows),
               "by_qtype": {k: sum(v) / len(v) for k, v in by_type.items()}, "seconds": time.time() - t0,
               "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
