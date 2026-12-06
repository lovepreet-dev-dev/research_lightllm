"""Run a VLM on Agri-LLaVA VQA-Bench test and write predictions + confidence evidence (JSONL).

  python scripts/infer_vqa.py --model Qwen/Qwen2.5-VL-7B-Instruct --out outputs/e1/qwen7b.jsonl
"""
import argparse
import json
import time
from pathlib import Path

import torch

from agrivlm.vlm import claim_gpu, generate_answers, load_image, load_vlm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--processor-from", help="processor repo when --model is a local checkpoint")
    ap.add_argument("--data", default="~/data/agri_llava/vqa")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--no-short-prompt", action="store_true")
    ap.add_argument("--max-patches", type=int, default=4)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--int8", action="store_true", help="dynamic int8 quantisation (CPU only)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rag", help="retrieval file (plan 12): its context block is put before each question")
    a = ap.parse_args()

    if a.device == "cuda":
        claim_gpu()
    else:
        torch.set_num_threads(a.threads)
    from agrivlm.data import load_val_rows, load_vqa_bench
    root = Path(a.data).expanduser()
    if a.split == "val":  # validation images live with the training images
        rows = load_val_rows(root.parent)
    else:
        rows = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    if a.rag:
        ctx = {}
        with open(a.rag, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    x = json.loads(line); ctx[x["question_id"]] = x["context"]
    if a.limit:   # before the context lookup: smoke retrieval files only cover the first N questions
        rows = rows[: a.limit]
    if a.rag:
        miss = [r["question_id"] for r in rows if r["question_id"] not in ctx]
        if miss:
            raise SystemExit(f"{len(miss)} questions have no retrieval context, e.g. {miss[:3]}")
        rows = [{**r, "question": f"{ctx[r['question_id']]}\n{r['question']}"} for r in rows]
    vlm = load_vlm(a.model, adapter=a.adapter, processor_from=a.processor_from, max_patches=a.max_patches,
                   device=a.device, dtype=torch.bfloat16 if a.device == "cuda" else torch.float32)
    if a.int8:
        from agrivlm.vlm import quantize_int8_cpu
        vlm = quantize_int8_cpu(vlm)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with out.open("w") as f:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i: i + a.batch_size]
            imgs = [load_image(root / "images" / r["image"]) for r in batch]
            for r, res in zip(batch, generate_answers(vlm, batch, imgs, a.max_new_tokens,
                                                      short_answer=not a.no_short_prompt)):
                f.write(json.dumps({"question_id": r["question_id"], "answer_type": r["answer_type"],
                                    "category": r["category"], **res}, ensure_ascii=False) + "\n")
            if i == 0 or (i // a.batch_size) % 20 == 0:
                print(f"{i + len(batch)}/{len(rows)}  {time.time() - t0:.0f}s  e.g. {res['answer']!r}", flush=True)
    meta = {"model": a.model, "adapter": a.adapter, "n": len(rows), "seconds": time.time() - t0,
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else None,
            "device": torch.cuda.get_device_name(0) if a.device == "cuda" else f"cpu x{a.threads}",
            "max_patches": a.max_patches, "int8": a.int8, "rag": a.rag}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
