"""Plan 14, Addendum C2: merge a LoRA adapter into its base VLM and save a full bf16 checkpoint (GPU, workq).

    python future/14_candx/merge_lora.py --base Qwen/Qwen2.5-VL-3B-Instruct --adapter <ck>/adapter --out <ck>/model

The merged folder loads like any trained student (``load_vlm(<ck>/model)``), so infer_items.py needs no change.
"""
import argparse
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from agrivlm.vlm import claim_gpu, load_vlm
    claim_gpu()
    vlm = load_vlm(a.base, adapter=a.adapter, merge_adapter=True, dtype=torch.bfloat16, device="cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vlm.model.save_pretrained(out, safe_serialization=True)
    vlm.processor.save_pretrained(out)
    n = sum(p.numel() for p in vlm.model.parameters())
    print(f"merged {a.adapter} into {a.base}: {n / 1e9:.2f}B parameters -> {out}")


if __name__ == "__main__":
    main()
