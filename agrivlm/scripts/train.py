"""Fine-tune a VLM on Agri-LLaVA training data: SFT (cross-entropy) or offline KD.

Teacher (LoRA):   python scripts/train.py --model Qwen/Qwen2.5-VL-7B-Instruct --lora --out ckpt/teacher
Student SFT:      python scripts/train.py --model OpenGVLab/InternVL3-1B-hf --out ckpt/sft
Student KD (ours):python scripts/train.py --model OpenGVLab/InternVL3-1B-hf --kd-cache cache/teacher \
                    --kd-kind rkl --class-balanced 0.999 --out ckpt/ours

Loss per training turn b (token means over its answer tokens), then a weighted mean over turns:
    L_b = ce_weight * CE_b + kd_weight * D_b(student || teacher)
with turn weight w_b = class-balanced weight of its pest/disease category (1 if disabled).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="~/data/agri_llava")
    ap.add_argument("--sources", default="vqa,instruct")
    ap.add_argument("--vqa-fraction", type=float, default=1.0, help="nested subset of VQA train images (E7)")
    ap.add_argument("--exclude-categories", help="JSON list of held-out categories (E4b)")
    ap.add_argument("--lora", action="store_true", help="LoRA on the language model (teacher)")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, help="optimizer steps cap (smoke tests)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-answer-tokens", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kd-cache", help="teacher top-k cache dir (enables KD)")
    ap.add_argument("--kd-kind", default="rkl", choices=["fkl", "rkl", "skl", "srkl"])
    ap.add_argument("--kd-alpha", type=float, default=0.1)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--class-balanced", type=float, default=0.0, help="beta for class-balanced turn weights (0=off)")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="first N training turns only (smoke tests)")
    ap.add_argument("--student-samples", help="add on-policy turns (KD only, no CE) from gen_student.py output")
    ap.add_argument("--init", help="initialise from this checkpoint dir instead of --model weights")
    ap.add_argument("--max-patches", type=int, default=4, help="InternVL image tiles (+ thumbnail)")
    ap.add_argument("--vision-lr", type=float, default=0.0, help=">0 unfreezes the vision encoder at this LR")
    ap.add_argument("--exclude-val", action="store_true", help="hold out the fixed validation images")
    ap.add_argument("--rag-train", help="plan 12 RAFT: retrieval file keyed by uid; its context is put before each turn's question")
    ap.add_argument("--cct", type=float, default=0.0,
                    help="plan 13 counterfactual case training: probability of renaming an eligible turn's category "
                         "(question, answer, same-category reference cases) with a fictitious name (needs --rag-train)")
    ap.add_argument("--cct-mode", default="cases", choices=["cases", "candx"],
                    help="cases: plan-13 eligibility (names in turn and a same-category case); candx: plan 14, "
                         "eligible = own category in the context's candidate list (own_in_candidates), renamed lines = "
                         "the file's cct_lines, names = category_names(pairs) + the category's name in its candidate line")
    return ap.parse_args()


class Pairs(torch.utils.data.Dataset):
    def __init__(self, pairs, cct: float = 0.0):
        self.pairs = pairs
        self.cct = cct

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        from agrivlm.vlm import load_image
        item = self.pairs[i]
        if self.cct and item.get("cct") and random.random() < self.cct:   # fresh fictitious name every time
            from agrivlm.cct import cct_prompt, pseudo_name
            q0, context, lines, names = item["cct"]
            prompt, ans = cct_prompt(q0, item["answer"], context, lines, names, pseudo_name(random))
            item = {**item, "question": prompt, "answer": ans}
        return item, load_image(item["image_path"])


def collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def load_cache(cache_dir: Path) -> dict:
    cache = {}
    for shard in sorted(cache_dir.glob("shard_*.pt")):
        cache.update(torch.load(shard, weights_only=False))
    return cache


def main() -> None:
    a = parse()
    from agrivlm.vlm import claim_gpu
    device = claim_gpu()
    from agrivlm.data import build_train_pairs, category_counts, student_sample_pairs
    from agrivlm.distill import class_balanced_weights, token_divergence
    from agrivlm.train_core import answer_logits, dense_from_topk, freeze_vision, per_row_mean
    from agrivlm.vlm import build_training_batch, load_vlm

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    exclude = set(json.loads(Path(a.exclude_categories).expanduser().read_text())) if a.exclude_categories else None
    pairs = build_train_pairs(a.data, a.sources.split(","), exclude, a.vqa_fraction, a.exclude_val)
    if a.student_samples:
        pairs = pairs + student_sample_pairs(pairs, a.student_samples)
    pairs = pairs[: a.limit] if a.limit else pairs
    if a.cct and not a.rag_train:
        raise SystemExit("--cct needs --rag-train")
    if a.rag_train:   # retrieval-augmented fine-tuning: same prompt format as infer_vqa.py --rag
        ctx, hits, cand = {}, {}, {}
        with open(a.rag_train, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    x = json.loads(line); ctx[x["uid"]] = x["context"]; hits[x["uid"]] = x.get("retrieved", [])
                    if a.cct_mode == "candx":
                        cand[x["uid"]] = x
        miss = [p["uid"] for p in pairs if p["uid"] not in ctx]
        if miss:
            raise SystemExit(f"{len(miss)} training turns have no retrieval context, e.g. {miss[:3]}")
        if a.cct and a.cct_mode == "candx":   # plan 14 (CanDx): rename when the own category is a candidate
            from agrivlm.cct import candx_names, category_names
            names = category_names(pairs)
            n_el = 0
            for p in pairs:
                x = cand[p["uid"]]
                if x["own_in_candidates"]:
                    nm = candx_names(names.get(p["category"], []), x["candidates"], p["category"])
                    p["cct"] = (p["question"], ctx[p["uid"]], list(x["cct_lines"]), nm); n_el += 1
            print(f"CanDx renaming: {n_el} of {len(pairs)} turns eligible (own category in the candidate list), "
                  f"renamed with probability {a.cct} per use")
        elif a.cct:
            from agrivlm.cct import category_names, eligible
            from agrivlm.data import category_from_image
            names = category_names(pairs)
            n_el = 0
            for p in pairs:
                nm = names.get(p["category"], [])
                same = [j + 1 for j, h in enumerate(hits[p["uid"]]) if category_from_image(h["image"]) == p["category"]]
                if eligible(p["question"], p["answer"], ctx[p["uid"]], same, nm):
                    p["cct"] = (p["question"], ctx[p["uid"]], same, nm); n_el += 1
            print(f"CCT: {n_el} of {len(pairs)} turns eligible, renamed with probability {a.cct} per use")
        pairs = [{**p, "question": f"{ctx[p['uid']]}\n{p['question']}"} for p in pairs]
    weights = {}
    if a.class_balanced > 0:
        counts = category_counts(p for p in pairs if p["category"] != "instruct")
        weights = class_balanced_weights(counts, a.class_balanced)
    cache = None
    if a.kd_cache:
        cache = {}
        for d in a.kd_cache.split(","):
            cache.update(load_cache(Path(d)))
        missing = [p["uid"] for p in pairs if p["uid"] not in cache]
        if missing:
            raise SystemExit(f"{len(missing)} training turns missing from KD cache, e.g. {missing[:3]}")
    print(f"{len(pairs)} training turns; class weights: {'on' if weights else 'off'}; KD: {a.kd_kind if cache else 'off'}")

    vlm = load_vlm(a.init or a.model, dtype=torch.bfloat16 if a.lora else torch.float32, device=device,
                   processor_from=a.model if a.init else None, max_patches=a.max_patches)
    model = vlm.model
    model.config.use_cache = False
    if a.lora:
        from peft import LoraConfig, get_peft_model
        for p in model.parameters():
            p.requires_grad_(False)
        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
        model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
    elif a.vision_lr <= 0:
        print(f"froze {freeze_vision(model) / 1e6:.0f}M vision parameters")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.lora:
        model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M")
    groups = [{"params": params, "lr": a.lr}]
    if a.vision_lr > 0 and not a.lora:
        vis = {id(p) for n, p in model.named_parameters() if ".vision_tower." in f".{n}" or ".visual." in f".{n}"}
        groups = [{"params": [p for p in params if id(p) not in vis], "lr": a.lr},
                  {"params": [p for p in params if id(p) in vis], "lr": a.vision_lr}]
        print(f"vision encoder unfrozen: {sum(p.numel() for p in groups[1]['params']) / 1e6:.0f}M params at lr {a.vision_lr}")
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999), fused=True)

    g = torch.Generator().manual_seed(a.seed)
    loader = torch.utils.data.DataLoader(Pairs(pairs, a.cct), batch_size=a.batch_size, shuffle=True, generator=g,
                                         collate_fn=collate, num_workers=a.num_workers, drop_last=True,
                                         persistent_workers=True)
    total = math.ceil(len(loader) * a.epochs / a.grad_accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    print(f"optimizer steps: {total} (warmup {warm}), batch {a.batch_size} x accum {a.grad_accum}")

    step, micro, t0 = 0, 0, time.time()
    log = (out / "train_log.jsonl").open("w")
    running = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "n": 0}
    while step < total:
        for items, images in loader:
            enc = build_training_batch(vlm, items, images, max_answer_tokens=a.max_answer_tokens).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, targets, row = answer_logits(model, enc)
            logits = logits.float()
            B = len(items)
            ce_tok = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
            ce = per_row_mean(ce_tok, row, B)
            kd = torch.zeros_like(ce)
            if cache is not None:
                ids = torch.cat([cache[it["uid"]]["ids"] for it in items]).to(device)
                lps = torch.cat([cache[it["uid"]]["logp"] for it in items]).to(device)
                if ids.shape[0] != logits.shape[0]:
                    raise RuntimeError(f"cache/student token mismatch: {ids.shape[0]} vs {logits.shape[0]}")
                teacher = dense_from_topk(ids, lps, logits.shape[-1])
                kd = per_row_mean(token_divergence(logits, teacher, a.kd_kind, a.kd_alpha), row, B)
            w = torch.tensor([weights.get(it["category"], 1.0) for it in items], device=device)
            use_ce = torch.tensor([float(it.get("ce", True)) for it in items], device=device)
            loss = ((a.ce_weight * ce * use_ce + a.kd_weight * kd) * w).sum() / w.sum()
            (loss / a.grad_accum).backward()
            running["loss"] += loss.item(); running["ce"] += ce.mean().item(); running["kd"] += kd.mean().item()
            running["n"] += 1
            micro += 1
            if micro % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total or step <= 3:
                rec = {k: running[k] / running["n"] for k in ("loss", "ce", "kd")}
                rec.update(step=step, lr=sched.get_last_lr()[0], elapsed_min=(time.time() - t0) / 60,
                           mem_gib=torch.cuda.max_memory_allocated() / 2**30)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                running = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "n": 0}
            if step >= total:
                break

    model.eval()
    if a.lora:
        model.save_pretrained(out / "adapter")
    else:
        model.to(torch.bfloat16).save_pretrained(out / "model", safe_serialization=True)
        vlm.processor.save_pretrained(out / "model")
    (out / "done.json").write_text(json.dumps({"steps": step, "minutes": (time.time() - t0) / 60}))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
