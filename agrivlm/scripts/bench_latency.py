"""E6: per-query latency, throughput and peak memory at batch size 1 (edge-style serving).

GPU (workq):  python scripts/bench_latency.py --model ckpt/ours/model --device cuda [--quant 4bit]
CPU (cpuq):   python scripts/bench_latency.py --model ckpt/ours/model --device cpu --threads 4
"""
import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--quant", default="none", choices=["none", "8bit", "4bit", "int8cpu"])
    ap.add_argument("--max-patches", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--data", default="~/data/agri_llava/vqa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from agrivlm.vlm import claim_gpu, generate_answers, load_image, load_vlm
    if a.device == "cuda":
        claim_gpu()
    else:
        torch.set_num_threads(a.threads)
    from agrivlm.data import load_vqa_bench
    root = Path(a.data).expanduser()
    rows = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    rows = rows[:: max(1, len(rows) // (a.n + a.warmup))][: a.n + a.warmup]

    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    if a.quant in ("none", "int8cpu"):
        vlm = load_vlm(a.model, adapter=a.adapter, dtype=dtype, device=a.device, max_patches=a.max_patches)
        if a.quant == "int8cpu":
            from agrivlm.vlm import quantize_int8_cpu
            vlm = quantize_int8_cpu(vlm)
    else:
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
        vlm = load_vlm(a.model, adapter=a.adapter, dtype=dtype, device="cpu")
        q = BitsAndBytesConfig(load_in_4bit=a.quant == "4bit", load_in_8bit=a.quant == "8bit",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        tmp = Path(a.out).with_suffix(".tmp_model")
        vlm.model.save_pretrained(tmp)
        vlm.model = AutoModelForImageTextToText.from_pretrained(tmp, quantization_config=q, device_map="cuda")
    n_params = sum(p.numel() for p in vlm.model.parameters())
    if a.device == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    lat, toks = [], []
    for i, r in enumerate(rows):
        img = load_image(root / "images" / r["image"])
        t = time.perf_counter()
        res = generate_answers(vlm, [r], [img], max_new_tokens=64)[0]
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t
        if i >= a.warmup:
            lat.append(dt); toks.append(res["n_tokens"])
    peak = (torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda"
            else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    q = statistics.quantiles(lat, n=20)
    out = {"model": a.model, "device": a.device, "quant": a.quant, "max_patches": a.max_patches, "threads": a.threads if a.device == "cpu" else None,
           "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None, "params_m": n_params / 1e6,
           "n": len(lat), "latency_mean_s": statistics.mean(lat), "latency_p50_s": statistics.median(lat),
           "latency_p95_s": q[18], "tokens_per_s": sum(toks) / sum(lat), "peak_mem_gib": peak}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
