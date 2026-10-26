"""Write θ(α) = (1-α)·θ_zero-shot + α·θ_fine-tuned as a loadable checkpoint (same architecture)."""
import argparse
import shutil
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zs", default="OpenGVLab/InternVL3-1B-hf")
    ap.add_argument("--ft", required=True, help="fine-tuned checkpoint dir (…/model)")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from agrivlm.vlm import claim_gpu
    claim_gpu()   # hold a GPU handle: the workq monitor kills CPU-busy processes without one
    from transformers import AutoModelForImageTextToText
    ft = AutoModelForImageTextToText.from_pretrained(a.ft, dtype=torch.float32)
    zs = AutoModelForImageTextToText.from_pretrained(a.zs, dtype=torch.float32).state_dict()
    sd = ft.state_dict()
    missing = [k for k in sd if k not in zs or zs[k].shape != sd[k].shape]
    if missing:
        raise SystemExit(f"{len(missing)} tensors differ in name/shape, e.g. {missing[:3]}")
    changed = 0
    with torch.no_grad():
        for k, v in sd.items():
            if v.is_floating_point():
                if not torch.equal(v, zs[k]):
                    changed += 1
                v.copy_((1 - a.alpha) * zs[k] + a.alpha * v)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ft.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    for f in Path(a.ft).iterdir():           # processor / tokenizer / chat template
        if f.suffix in {".json", ".jinja"} and f.name not in {"config.json", "generation_config.json"}:
            shutil.copy(f, out / f.name)
    print(f"alpha={a.alpha}: interpolated {changed} tensors that differ between zero-shot and fine-tuned -> {out}")


if __name__ == "__main__":
    main()
