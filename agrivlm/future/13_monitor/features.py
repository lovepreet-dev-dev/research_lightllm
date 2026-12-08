"""Plan 13 (workq): language-side features of a student for the novelty baselines.

* ``--hidden``: last-layer hidden state of the language model at the final prompt position (the state that
  produces the first answer token) for every VQA-Bench test question and for the student's own training turns
  (memory for kNN / Mahalanobis baselines in the LLM space). Saved as float16 npz.
* ``--samples K``: K answers per test question sampled at temperature 1 (self-consistency baseline: agreement
  of the samples with the greedy answer, number of distinct answers).

  python future/13_monitor/features.py --model ckpt/f13/split0/sft_s0/model --split 0 --out outputs/f13/split0/sft_s0 \
      --hidden --samples 5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("~/data/agri_llava").expanduser()


@torch.no_grad()
def last_prompt_states(vlm, rows: list[dict], bs: int = 16) -> np.ndarray:
    from agrivlm.vlm import _encode, load_image, prompt_text
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i: i + bs]
        texts = [prompt_text(vlm, r["question"]) for r in b]   # single-turn, like the test prompts
        enc = _encode(vlm, texts, [load_image(r["image_path"]) for r in b], padding_side="left").to(vlm.device)
        h = vlm.model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1][:, -1]
        out.append(h.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


@torch.no_grad()
def sample_answers(vlm, rows: list[dict], k: int, seed: int, bs: int = 8, max_new_tokens: int = 32) -> list[list[str]]:
    from agrivlm.vlm import END, _encode, load_image, prompt_text
    tok = vlm.tokenizer
    stop = sorted({tok.convert_tokens_to_ids(END), tok.eos_token_id, tok.pad_token_id} - {None})
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i: i + bs]
        enc = _encode(vlm, [prompt_text(vlm, r["question"]) for r in b], [load_image(r["image_path"]) for r in b],
                      padding_side="left").to(vlm.device)
        g = vlm.model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, num_return_sequences=k,
                               max_new_tokens=max_new_tokens, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        g = g[:, enc["input_ids"].shape[1]:]
        txt = [tok.decode([t for t in seq.tolist() if t not in stop], skip_special_tokens=True).strip() for seq in g]
        out += [txt[j * k:(j + 1) * k] for j in range(len(b))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, help="0|1|2 or none: which training turns form the hidden-state memory")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--hidden", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from agrivlm.vlm import claim_gpu, load_vlm
    claim_gpu()
    from agrivlm.data import build_train_pairs, load_vqa_bench
    test = load_vqa_bench(ROOT / "vqa/agri_llava_vqa_test_question.jsonl", ROOT / "vqa/agri_llava_vqa_test_answer.json")
    for r in test:
        r["image_path"] = str(ROOT / "vqa/images" / r["image"])
    held = set() if a.split == "none" else set(json.loads((ROOT / f"heldout_categories_split{a.split}.json").read_text()))
    train = build_train_pairs(ROOT, ("vqa",), exclude_categories=held or None)
    if a.limit:
        test, train = test[: a.limit], train[: a.limit]
    vlm = load_vlm(a.model)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    if a.hidden:
        np.savez(f"{out}_hidden.npz", test=last_prompt_states(vlm, test), test_qid=np.array([r["question_id"] for r in test]),
                 train=last_prompt_states(vlm, train), train_uid=np.array([t["uid"] for t in train]),
                 train_category=np.array([t["category"] for t in train]))
        print("hidden states saved", flush=True)
    if a.samples:
        s = sample_answers(vlm, test, a.samples, a.seed)
        Path(f"{out}_samples.jsonl").write_text("\n".join(json.dumps({"question_id": r["question_id"], "samples": x},
                                                                       ensure_ascii=False) for r, x in zip(test, s)) + "\n")
        print("samples saved, e.g.", s[0], flush=True)


if __name__ == "__main__":
    main()
