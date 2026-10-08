"""E6 — measure what "lightweight" costs on real hardware.

For one model at one precision: end-to-end latency per question (image preprocessing
+ generation), generated tokens per second, peak memory, weight footprint and parameter
count. Run it for the student at bf16 / int8 / int4 on the GPU, at fp16 on the M1
(an 8 GB edge-class proxy), and once for the teacher to feed the cost model.

Accuracy at each precision comes from ``scripts/predict.py --precision ...`` on the
full test split; this script only times a subset.

    python scripts/benchmark_deploy.py --model student --path outputs/student_rkl/final \\
        --precision int4 --n 100 --out outputs/deploy/student_rkl_int4.json
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

from agrivlm.data import read_jsonl
from agrivlm.utils import parse_args


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_memory_gb(device: torch.device) -> dict:
    out = {}
    if device.type == "cuda":
        out["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
        out["gpu_peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 2**30
    elif device.type == "mps":
        out["mps_driver_allocated_gb"] = torch.mps.driver_allocated_memory() / 2**30
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["process_peak_rss_gb"] = rss / (2**30 if sys.platform == "darwin" else 2**20)
    return out


def model_footprint(model: torch.nn.Module) -> dict:
    params = sum(p.numel() for p in model.parameters())
    nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    nbytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return {"parameters_millions": params / 1e6, "weights_gb": nbytes / 2**30}


def benchmark(model, rows: list[dict], n: int, warmup: int = 3, max_new_tokens: int = 128) -> dict:
    device = model.device
    for row in rows[:warmup]:
        model.generate(row, max_new_tokens=max_new_tokens)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latencies, tokens = [], []
    for row in rows[warmup:warmup + n]:
        _sync(device)
        t0 = time.perf_counter()
        rec = model.generate(row, max_new_tokens=max_new_tokens)
        _sync(device)
        latencies.append(time.perf_counter() - t0)
        tokens.append(rec["n_tokens"])
    if not latencies:
        raise ValueError("no rows left to time after warm-up")
    lat_sorted = sorted(latencies)
    return {
        "n_timed": len(latencies),
        "mean_latency_s": statistics.mean(latencies),
        "p50_latency_s": lat_sorted[len(lat_sorted) // 2],
        "p95_latency_s": lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))],
        "tokens_per_s": sum(tokens) / sum(latencies),
        "mean_new_tokens": statistics.mean(tokens),
        **_peak_memory_gb(device),
        **model_footprint(model.model),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=["student", "teacher"])
    p.add_argument("--path", default=None)
    p.add_argument("--lora", default=None)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32", "int8", "int4"])
    p.add_argument("--split", default="data/processed/test.jsonl")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-tiles", type=int, default=6)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    return p


def main(argv=None) -> dict:
    args = parse_args(build_parser(), argv)
    from agrivlm.models import load_model
    if args.model == "student":
        model = load_model("student", args.path, device=args.device, precision=args.precision,
                           max_tiles=args.max_tiles)
    else:
        model = load_model("teacher", args.path, lora_path=args.lora, device=args.device,
                           precision=args.precision)
    rows = read_jsonl(args.split)
    result = {"model": args.model, "path": args.path, "precision": args.precision,
              "device": str(model.device), "platform": platform.platform(),
              "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              **benchmark(model, rows, args.n, args.warmup, args.max_new_tokens)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
