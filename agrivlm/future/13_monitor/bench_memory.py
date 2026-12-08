"""Plan 13 (cpuq): edge-side cost of the case memory on 4 CPU cores, batch 1, FP32.

Per query: (a) the student answering a plain prompt, (b) the student answering with the 5 reference cases in its
prompt (RAFT/CCT format), (c) the memory lookup: the memory encoder on the photo plus the similarity search over
the stored vectors. Latency does not depend on the fine-tuned weights, so the zero-shot InternVL3-1B (same
architecture) is timed. 1 image tile (the fast edge setting of paper 1) and the default 4 tiles.

  python future/13_monitor/bench_memory.py --rag outputs/f13/rag/test_seen_nd_split0.jsonl --out outputs/f13/bench_cpu.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("~/data/agri_llava").expanduser()


def timed(fn, n_warm, items):
    out = []
    for i, it in enumerate(items):
        t = time.perf_counter(); fn(it); dt = time.perf_counter() - t
        if i >= n_warm:
            out.append(dt)
    return {"mean_s": statistics.mean(out), "p50_s": statistics.median(out), "n": len(out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", required=True)
    ap.add_argument("--view", default=None, help="memory encoder view (default: outputs/f13/view.json)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from agrivlm.data import load_vqa_bench
    from agrivlm.vlm import generate_answers, load_image, load_vlm
    rows = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    ctx = {x["question_id"]: x["context"] for x in map(json.loads, Path(a.rag).read_text().splitlines()) if x}
    step = max(1, len(rows) // (a.n + a.warmup))
    rows = rows[::step][: a.n + a.warmup]
    for r in rows:
        r["img"] = load_image(ROOT / "vqa/images" / r["image"])
    res = {"threads": a.threads, "n": a.n}
    for tiles in (1, 4):
        vlm = load_vlm("OpenGVLab/InternVL3-1B-hf", dtype=torch.float32, device="cpu", max_patches=tiles)
        res[f"plain_{tiles}tile"] = timed(lambda r: generate_answers(vlm, [r], [r["img"]], 64), a.warmup, rows)
        rag_rows = [{**r, "question": f"{ctx[r['question_id']]}\n{r['question']}"} for r in rows]
        res[f"cases_{tiles}tile"] = timed(lambda r: generate_answers(vlm, [r], [r["img"]], 64), a.warmup, rag_rows)
        ids = [len(vlm.tokenizer(c)["input_ids"]) for c in (ctx[r["question_id"]] for r in rows)]
        res["context_tokens_mean"] = float(np.mean(ids))
        print(tiles, res, flush=True)
        del vlm
    view = a.view or json.loads(Path("outputs/f13/view.json").read_text())["chosen"]["view"]
    if view.startswith("clip"):
        from transformers import AutoModel, AutoProcessor
        m = AutoModel.from_pretrained("openai/clip-vit-large-patch14", dtype=torch.float32).eval()
        p = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
        enc = lambda img: m.get_image_features(**p(images=[img], return_tensors="pt"))  # noqa: E731
    else:
        from transformers import AutoImageProcessor
        from transformers import AutoModel as AM
        name = {"dinov2_b": "facebook/dinov2-base", "dinov2_l": "facebook/dinov2-large"}[view.rsplit("_", 1)[0]]
        m = AM.from_pretrained(name, dtype=torch.float32).eval(); p = AutoImageProcessor.from_pretrained(name)
        enc = lambda img: m(**p(images=[img], return_tensors="pt")).last_hidden_state[:, 0]  # noqa: E731
    mem = np.random.default_rng(0).standard_normal((2000, 1024)).astype(np.float32)   # 5x the VQA-Bench memory
    with torch.no_grad():
        res["memory_encoder"] = timed(lambda r: enc(r["img"]), a.warmup, rows)
    q = mem[0]
    res["similarity_search_2000_ms"] = 1000 * timed(lambda r: np.argsort(-(mem @ q))[:5], a.warmup, rows)["mean_s"]
    res["memory_encoder_view"] = view
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
