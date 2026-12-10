"""Plan 14 (CanDx): load one model once and run several inference tasks; finished outputs are skipped.

  python future/14_candx/infer_items.py --model ckpt/f14/fold0/sft_s0/model --items cache/f14/items_fold0.jsonl \
      --task vqa:outputs/f14/fold0/sft_s0_vqa_none.jsonl \
      --task items:outputs/f14/fold0/sft_s0_items_full_candx.jsonl:cache/f14/ctx/items_fold0_full_candx.jsonl \
      --task cand:outputs/f14/fold0/sft_s0_cand_full.jsonl:cache/f14/ctx/items_fold0_full_candx.jsonl:outputs/f14/fold0/sft_s0_items_full_candx.jsonl \
      --task samples:outputs/f14/fold0/sft_s0_samples_none.jsonl

Task syntax KIND:OUT[:CTX[:GREEDY]] (CTX = context file; the prompt is context + newline + question, as in training
and in ``infer_vqa.py --rag``):
  vqa      VQA-Bench test (429 Q), greedy; same record format and settings as ``scripts/infer_vqa.py`` (batch 32,
           64 new tokens, short-answer prompt)
  items    the evaluation items (``--items``), greedy answer + token statistics (``generate_answers``), keyed item_id
  samples  ``--samples`` answers per item at temperature 1 (top_p 1, top_k 0; 32 new tokens; seed ``--seed``)
  cand     candidate scoring: pool = the context's candidates (source memory) + the greedy answer of the GREEDY items
           file (source greedy; skipped when empty or official F1 >= 0.5 with a candidate name); each name is scored
           by the sum of the log-probabilities of its answer tokens, including the end-of-turn token, with the same
           image, question and context (``n_tokens`` counts the same tokens)
"""
import argparse
import json
import time
from pathlib import Path

import torch

DATA = Path("~/data/agri_llava/vqa").expanduser()


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_atomic(out: Path, rows: list[dict], meta: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(out)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))


def f1(a: str, b: str) -> float:
    from agrivlm.third_party.agri_llava_eval.evaluate_metrics import calculate_f1score
    from agrivlm.third_party.agri_llava_eval.glossary import normalize_word
    return float(calculate_f1score(normalize_word(str(a).lower()), normalize_word(str(b).lower()))[0])


def build_pool(cands: list[dict], greedy: str) -> list[dict]:
    pool = [{"name": c["name"], "source": "memory", "category": c["category"]} for c in cands]
    g = (greedy or "").strip()
    if g and all(f1(g, c["name"]) < 0.5 for c in cands):
        pool.append({"name": g, "source": "greedy", "category": None})
    return pool


def with_context(rows: list[dict], ctx_path: str | None, key: str) -> list[dict]:
    if not ctx_path:
        return rows
    ctx = {x[key]: x["context"] for x in read_jsonl(ctx_path)}
    miss = [r[key] for r in rows if r[key] not in ctx]
    if miss:
        raise SystemExit(f"{len(miss)} rows have no context in {ctx_path}, e.g. {miss[:3]}")
    return [{**r, "question": f"{ctx[r[key]]}\n{r['question']}"} for r in rows]


@torch.no_grad()
def score_answers(vlm, rows: list[dict], images: list) -> list[tuple[float, int]]:
    """(sum log-prob, n tokens) of each row's ``answer`` given its prompt (teacher forcing, end token included)."""
    from agrivlm.train_core import answer_logits
    from agrivlm.vlm import build_training_batch
    enc = build_training_batch(vlm, rows, images).to(vlm.device)
    logits, targets, row = answer_logits(vlm.model, enc)
    lp = torch.log_softmax(logits.float(), -1).gather(-1, targets[:, None]).squeeze(-1)
    n = len(rows)
    tot = torch.zeros(n, device=lp.device).index_add_(0, row, lp)
    cnt = torch.zeros(n, device=lp.device).index_add_(0, row, torch.ones_like(lp))
    return [(round(float(t), 5), int(c)) for t, c in zip(tot.tolist(), cnt.tolist())]


@torch.no_grad()
def sample_answers(vlm, rows: list[dict], k: int, seed: int, bs: int = 8, max_new_tokens: int = 32) -> list[list[str]]:
    """As ``future/13_monitor/features.py`` (plan 13), with the image path and question of each row."""
    from agrivlm.vlm import END, _encode, load_image, prompt_text
    tok = vlm.tokenizer
    stop = sorted({tok.convert_tokens_to_ids(END), tok.eos_token_id, tok.pad_token_id} - {None})
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i: i + bs]
        enc = _encode(vlm, [prompt_text(vlm, r["question"]) for r in b], [load_image(r["image_path"]) for r in b],
                      padding_side="left").to(vlm.device)
        g = vlm.model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                               num_return_sequences=k, max_new_tokens=max_new_tokens, eos_token_id=stop,
                               pad_token_id=tok.pad_token_id)
        g = g[:, enc["input_ids"].shape[1]:]
        txt = [tok.decode([t for t in seq.tolist() if t not in stop], skip_special_tokens=True).strip() for seq in g]
        out += [txt[j * k:(j + 1) * k] for j in range(len(b))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", help="cache/f14/items_<setting>.jsonl (items, samples, cand tasks)")
    ap.add_argument("--task", action="append", default=[], help="KIND:OUT[:CTX[:GREEDY]]")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cand-batch", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-patches", type=int, default=4)
    ap.add_argument("--limit", type=int, help="first N rows only (smoke tests)")
    a = ap.parse_args()
    tasks = []
    for t in a.task:
        parts = t.split(":")
        kind, out = parts[0], Path(parts[1])
        if kind not in ("vqa", "items", "samples", "cand") or (kind == "cand" and len(parts) != 4):
            raise SystemExit(f"bad task {t!r}")
        if out.exists() and out.stat().st_size > 0:
            print(f"skip {out} (done)"); continue   # noqa: E702
        tasks.append((kind, out, parts[2] if len(parts) > 2 and parts[2] else None, parts[3] if len(parts) > 3 else None))
    if not tasks:
        print("nothing to do"); return   # noqa: E702
    from agrivlm.vlm import claim_gpu, generate_answers, load_image, load_vlm
    claim_gpu()
    from agrivlm.data import load_vqa_bench
    vlm = load_vlm(a.model, max_patches=a.max_patches, device="cuda", dtype=torch.bfloat16)
    items = read_jsonl(a.items) if a.items else []
    if a.limit:
        items = items[: a.limit]
    for kind, out, ctx, greedy in tasks:
        t0 = time.time()
        meta = {"model": a.model, "kind": kind, "context": ctx, "items": a.items, "max_patches": a.max_patches}
        if kind == "vqa":
            rows = load_vqa_bench(DATA / "agri_llava_vqa_test_question.jsonl", DATA / "agri_llava_vqa_test_answer.json")
            rows = with_context(rows[: a.limit] if a.limit else rows, ctx, "question_id")
            res_rows = []
            for i in range(0, len(rows), a.batch_size):
                b = rows[i: i + a.batch_size]
                for r, res in zip(b, generate_answers(vlm, b, [load_image(DATA / "images" / r["image"]) for r in b],
                                                      a.max_new_tokens)):
                    res_rows.append({"question_id": r["question_id"], "answer_type": r["answer_type"],
                                     "category": r["category"], **res})
        elif kind == "items":
            rows = with_context(items, ctx, "item_id")
            res_rows = []
            for i in range(0, len(rows), a.batch_size):
                b = rows[i: i + a.batch_size]
                for r, res in zip(b, generate_answers(vlm, b, [load_image(r["image_path"]) for r in b], a.max_new_tokens)):
                    res_rows.append({"item_id": r["item_id"], "role": r["role"], "category": r["category"], **res})
        elif kind == "samples":
            rows = with_context(items, ctx, "item_id")
            meta.update(samples=a.samples, temperature=1.0, seed=a.seed)
            res_rows = [{"item_id": r["item_id"], "role": r["role"], "category": r["category"], "samples": s}
                        for r, s in zip(rows, sample_answers(vlm, rows, a.samples, a.seed))]
        else:   # cand
            cx = {x["item_id"]: x for x in read_jsonl(ctx)}
            gr = {x["item_id"]: x["answer"] for x in read_jsonl(greedy)}
            miss = [r["item_id"] for r in items if r["item_id"] not in cx or r["item_id"] not in gr]
            if miss:
                raise SystemExit(f"{len(miss)} items lack a context or a greedy answer, e.g. {miss[:3]}")
            flat = []   # (item index, pool index, scoring row)
            pools = []
            for i, r in enumerate(items):
                pool = build_pool(cx[r["item_id"]]["candidates"], gr[r["item_id"]])
                pools.append(pool)
                q = f"{cx[r['item_id']]['context']}\n{r['question']}"
                flat += [(i, j, {"question": q, "answer": p["name"], "short_answer": True}) for j, p in enumerate(pool)]
            imgs, failed = {}, 0
            for s in range(0, len(flat), a.cand_batch):
                b = flat[s: s + a.cand_batch]
                imgs = {i: imgs[i] if i in imgs else load_image(items[i]["image_path"]) for i in {x[0] for x in b}}
                try:
                    scores = score_answers(vlm, [x[2] for x in b], [imgs[x[0]] for x in b])
                except ValueError:     # tokenisation mismatch of one odd answer: score rows one by one
                    scores = []
                    for x in b:
                        try:
                            scores += score_answers(vlm, [x[2]], [imgs[x[0]]])
                        except ValueError:
                            scores.append((None, None)); failed += 1   # noqa: E702
                for (i, j, _), (lp, n) in zip(b, scores):
                    pools[i][j].update(sum_logprob=lp, n_tokens=n)
            res_rows = [{"item_id": r["item_id"], "role": r["role"], "category": r["category"], "pool": p}
                        for r, p in zip(items, pools)]
            meta.update(greedy=greedy, failed=failed, mean_pool=sum(map(len, pools)) / max(1, len(pools)),
                        score="sum log p(answer tokens + end token)")
        meta.update(n=len(res_rows), seconds=time.time() - t0,
                    device=torch.cuda.get_device_name(0), peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30)
        write_atomic(out, res_rows, meta)
        print(f"{kind} -> {out}: {len(res_rows)} rows, {meta['seconds']:.0f}s; e.g. "
              f"{json.dumps(res_rows[0], ensure_ascii=False)[:300]}", flush=True)


if __name__ == "__main__":
    main()
