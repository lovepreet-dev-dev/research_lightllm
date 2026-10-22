"""E3: teacher-forced top-k log-probabilities on every training answer token (offline KD cache).

  python scripts/cache_teacher.py --model Qwen/Qwen2.5-VL-7B-Instruct --adapter ckpt/teacher/adapter --out cache/teacher

Writes shards {uid: {"ids": int32[L, k], "logp": float16[L, k]}} where L = answer tokens + END,
in the same order the student's label positions have (see agrivlm.train_core.answer_logits).
"""
import argparse
import json
import time
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="~/data/agri_llava")
    ap.add_argument("--sources", default="vqa,instruct")
    ap.add_argument("--vqa-fraction", type=float, default=1.0, help="nested subset of VQA train images (E7)")
    ap.add_argument("--exclude-categories")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-answer-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--student-samples", help="score these student samples (gen:<uid>) instead of ground truth")
    a = ap.parse_args()

    from agrivlm.vlm import claim_gpu
    device = claim_gpu()
    from agrivlm.data import build_train_pairs, student_sample_pairs
    from agrivlm.train_core import answer_logits
    from agrivlm.vlm import build_training_batch, load_image, load_vlm

    exclude = set(json.loads(Path(a.exclude_categories).expanduser().read_text())) if a.exclude_categories else None
    pairs = build_train_pairs(a.data, a.sources.split(","), exclude, a.vqa_fraction)
    if a.student_samples:
        pairs = student_sample_pairs(pairs, a.student_samples)
    pairs = pairs[: a.limit]
    vlm = load_vlm(a.model, adapter=a.adapter, device=device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    shard, n_shard, t0 = {}, 0, time.time()
    mass, n_tok, top1 = 0.0, 0, 0
    with torch.no_grad():
        for i in range(0, len(pairs), a.batch_size):
            items = pairs[i: i + a.batch_size]
            imgs = [load_image(p["image_path"]) for p in items]
            enc = build_training_batch(vlm, items, imgs, max_answer_tokens=a.max_answer_tokens).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, targets, row = answer_logits(vlm.model, enc)
            logp = torch.log_softmax(logits.float(), -1)
            lp, ids = logp.topk(a.top_k, -1)
            mass += lp.exp().sum(-1).sum().item(); n_tok += lp.shape[0]
            top1 += (ids[:, 0] == targets).sum().item()
            for b, it in enumerate(items):
                m = row == b
                shard[it["uid"]] = {"ids": ids[m].to(torch.int32).cpu(), "logp": lp[m].to(torch.float16).cpu()}
            if len(shard) >= a.shard_size:
                torch.save(shard, out / f"shard_{n_shard:03d}.pt"); shard, n_shard = {}, n_shard + 1
            if (i // a.batch_size) % 200 == 0:
                print(f"{i + len(items)}/{len(pairs)} {time.time() - t0:.0f}s top-k mass {mass / n_tok:.4f}", flush=True)
    if shard:
        torch.save(shard, out / f"shard_{n_shard:03d}.pt")
    stats = {"turns": len(pairs), "tokens": n_tok, "mean_topk_mass": mass / n_tok,
             "teacher_top1_acc_on_gt": top1 / n_tok, "k": a.top_k, "minutes": (time.time() - t0) / 60}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
