"""E4c step 1: sample the student's own answers on training prompts (on-policy data for KD).

  python scripts/gen_student.py --model ckpt/e4/sft_s0/model --out cache/e4c/student_samples.jsonl

Writes {"uid", "answer"} per training turn. The teacher then scores these sequences
(cache_teacher.py --extra-pairs) and the student is trained to match the teacher on them —
generalised KD (Agarwal et al., ICLR 2024) with one frozen sampling round.
"""
import argparse
import json
import time
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="~/data/agri_llava")
    ap.add_argument("--sources", default="vqa,instruct")
    ap.add_argument("--vqa-fraction", type=float, default=1.0, help="nested subset of VQA train images (E7)")
    ap.add_argument("--exclude-categories")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    from agrivlm.vlm import claim_gpu
    claim_gpu()
    from agrivlm.data import build_train_pairs
    from agrivlm.vlm import END, _encode, load_image, load_vlm, prompt_text

    torch.manual_seed(a.seed)
    exclude = set(json.loads(Path(a.exclude_categories).expanduser().read_text())) if a.exclude_categories else None
    pairs = build_train_pairs(a.data, a.sources.split(","), exclude, a.vqa_fraction)[: a.limit]
    vlm = load_vlm(a.model)
    tok = vlm.tokenizer
    stop = sorted({tok.convert_tokens_to_ids(END), tok.eos_token_id, tok.pad_token_id} - {None})
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(str(out) + ".tmp", "w") as f, torch.no_grad():
        for i in range(0, len(pairs), a.batch_size):
            items = pairs[i: i + a.batch_size]
            texts = [prompt_text(vlm, p["question"], p["history"], p["short_answer"]) for p in items]
            enc = _encode(vlm, texts, [load_image(p["image_path"]) for p in items], "left").to(vlm.device)
            maxn = 32 if all(p["short_answer"] for p in items) else a.max_new_tokens
            gen = vlm.model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=1.0, top_k=0,
                                     max_new_tokens=maxn, eos_token_id=stop, pad_token_id=tok.pad_token_id,
                                     repetition_penalty=1.0)[:, enc["input_ids"].shape[1]:]
            for p, ids in zip(items, gen.tolist()):
                n = next((k for k, t in enumerate(ids) if t in stop), len(ids))
                f.write(json.dumps({"uid": p["uid"], "answer": tok.decode(ids[:n], skip_special_tokens=True).strip()},
                                   ensure_ascii=False) + "\n")
            if (i // a.batch_size) % 50 == 0:
                print(f"{i + len(items)}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    Path(str(out) + ".tmp").rename(out)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
