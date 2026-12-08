"""One interface over the vision-language models used in the paper (transformers >= 5).

Supported: Qwen2.5-VL (teacher / 3B reference) and InternVL3-hf (student). Both use the Qwen2
tokenizer and the ``<|im_start|> ... <|im_end|>`` chat format, so an answer string tokenises to the
same ids under teacher and student — the property the offline KD cache relies on.

Prompt: chat template with the image first, then the question (+ a short-answer instruction for
VQA-Bench). Training targets are ``answer + <|im_end|>``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image

SHORT_ANSWER = "Answer the question using a single word or phrase."
END = "<|im_end|>"
IGNORE_INDEX = -100


def claim_gpu() -> torch.device:
    """Open the CUDA context before any heavy CPU work.

    The NITJ workq monitor kills processes that use CPU while holding no GPU handle, and model
    loading is CPU-heavy, so every GPU job calls this first.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible — run inside a workq job with CUDA_VISIBLE_DEVICES set")
    torch.zeros(1, device="cuda")
    return torch.device("cuda")


@dataclass
class VLM:
    name: str
    model: torch.nn.Module
    processor: object
    family: str
    image_kwargs: dict = field(default_factory=dict)

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device


def family_of(name: str) -> str:
    cfg = Path(name).expanduser() / "config.json"
    if cfg.exists():  # local checkpoint: trust its model_type
        import json
        name = json.loads(cfg.read_text()).get("model_type", name)
    n = name.lower()
    if "internvl" in n:
        return "internvl"
    if "qwen2.5-vl" in n or "qwen2_5_vl" in n:
        return "qwen2_5_vl"
    raise ValueError(f"unsupported model {name!r}")


def load_processor(name: str, max_pixels: int = 512 * 28 * 28, max_patches: int = 4) -> tuple[object, str, dict]:
    """Processor with the image budget applied, its model family, and per-call image kwargs."""
    from transformers import AutoProcessor

    fam = family_of(name)
    if fam == "qwen2_5_vl":
        min_pixels = 64 * 28 * 28
        processor = AutoProcessor.from_pretrained(name, min_pixels=min_pixels, max_pixels=max_pixels)
        ip = processor.image_processor  # the hub config's own max_pixels (~12.8 MP) must not win
        ip.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        ip.min_pixels, ip.max_pixels = min_pixels, max_pixels
        return processor, fam, {}
    return AutoProcessor.from_pretrained(name), fam, {"crop_to_patches": True, "max_patches": max_patches}


def load_vlm(name: str, adapter: str | None = None, merge_adapter: bool = True,
             dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cuda",
             max_pixels: int = 512 * 28 * 28, max_patches: int = 4,
             attn_implementation: str = "sdpa", processor_from: str | None = None) -> VLM:
    from transformers import AutoModelForImageTextToText

    processor, fam, image_kwargs = load_processor(processor_from or name, max_pixels, max_patches)
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype=dtype, attn_implementation=attn_implementation).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if merge_adapter:
            model = model.merge_and_unload()
    model.eval()
    vlm = VLM(name=name, model=model, processor=processor, family=fam, image_kwargs=image_kwargs)
    if END not in vlm.tokenizer.get_vocab():
        raise ValueError(f"{name}: tokenizer lacks {END}")
    return vlm


def quantize_int8_cpu(vlm: VLM) -> VLM:
    """Dynamic int8 quantisation of every nn.Linear (weights int8, activations quantised on the fly).

    CPU-only (PyTorch dynamic quantisation); used for the edge-latency study (plan 03).
    """
    vlm.model = torch.ao.quantization.quantize_dynamic(vlm.model.float().cpu(), {torch.nn.Linear}, dtype=torch.qint8)
    return vlm


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def build_messages(question: str, history: Sequence[tuple[str, str]] = (),
                   short_answer: bool = True) -> list[dict]:
    """Chat messages with the image attached to the first user turn."""
    msgs: list[dict] = []
    turns = list(history) + [(question, None)]
    for i, (q, a) in enumerate(turns):
        text = f"{q}\n{SHORT_ANSWER}" if (short_answer and a is None) else q
        content = ([{"type": "image"}] if i == 0 else []) + [{"type": "text", "text": text}]
        msgs.append({"role": "user", "content": content})
        if a is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
    return msgs


def prompt_text(vlm: VLM, question: str, history: Sequence[tuple[str, str]] = (),
                short_answer: bool = True) -> str:
    return vlm.processor.apply_chat_template(
        build_messages(question, history, short_answer), tokenize=False, add_generation_prompt=True)


def _encode(vlm: VLM, texts: list[str], images: list[Image.Image], padding_side: str) -> dict:
    tok = vlm.tokenizer
    old = tok.padding_side
    tok.padding_side = padding_side
    try:
        return vlm.processor(text=texts, images=images, padding=True, padding_side=padding_side,
                             return_tensors="pt", **vlm.image_kwargs)
    finally:
        tok.padding_side = old


def answer_ids(vlm: VLM, answer: str) -> list[int]:
    return vlm.tokenizer(answer.strip() + END, add_special_tokens=False)["input_ids"]


def build_training_batch(vlm: VLM, items: Sequence[dict], images: Sequence[Image.Image],
                         short_answer: bool = True, max_answer_tokens: int = 384) -> dict:
    """Processor inputs for teacher-forced training with ``labels`` only on answer tokens.

    ``items`` need ``question``, ``answer`` and optionally ``history``. Answers longer than
    ``max_answer_tokens`` are truncated (the END token is then dropped). Each row's label span is
    checked against the standalone tokenisation of its answer, so teacher and student label
    positions correspond one-to-one.
    """
    texts, targets = [], []
    for it in items:
        ids = answer_ids(vlm, it["answer"])[:max_answer_tokens]
        targets.append(ids)
        prompt = prompt_text(vlm, it["question"], it.get("history", ()), it.get("short_answer", short_answer))
        texts.append(prompt + vlm.tokenizer.decode(ids))
    enc = _encode(vlm, texts, list(images), padding_side="right")
    input_ids, attn = enc["input_ids"], enc["attention_mask"]
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    for b, ids in enumerate(targets):
        end = int(attn[b].nonzero()[-1]) + 1  # last real token; independent of padding side
        span = input_ids[b, end - len(ids):end].tolist()
        if span != ids:
            raise ValueError(f"answer tokenisation mismatch in row {b}: {span[:8]} vs {ids[:8]}")
        labels[b, end - len(ids):end] = torch.tensor(ids)
    enc["labels"] = labels
    return enc


@torch.no_grad()
def mcq_letter_probs(vlm: VLM, prompts: Sequence[str], images: Sequence[Sequence[Image.Image]],
                     letters: str = "ABCD") -> torch.Tensor:
    """P(letter) for multiple-choice prompts from one forward pass, renormalised over ``letters``.

    Each prompt may come with several images (all placed before the text in one user turn).
    Returns a (B, len(letters)) tensor on CPU.
    """
    tok = vlm.tokenizer
    texts = []
    for p, ims in zip(prompts, images):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in ims] + [{"type": "text", "text": p}]}]
        texts.append(vlm.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    if any(len(ims) for ims in images):
        enc = _encode(vlm, texts, [list(ims) for ims in images], padding_side="left").to(vlm.device)
    else:   # text-only prompts (paper 2 modality ablation): no image tokens at all
        old = tok.padding_side
        tok.padding_side = "left"
        try:
            enc = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(vlm.device)
        finally:
            tok.padding_side = old
    logits = vlm.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    ids = []
    for L in letters:
        cand = _variant_ids(tok, [L, " " + L])
        if not cand:
            raise ValueError(f"letter {L!r} is not a single token")
        ids.append(cand)
    lp = torch.log_softmax(logits, -1)
    per = torch.stack([torch.logsumexp(lp[:, c], -1) for c in ids], -1)
    return torch.softmax(per, -1).cpu()


def _variant_ids(tok, words: Sequence[str]) -> list[int]:
    out = set()
    for w in words:
        ids = tok(w, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            out.add(ids[0])
    return sorted(out)


@torch.no_grad()
def generate_answers(vlm: VLM, items: Sequence[dict], images: Sequence[Image.Image],
                     max_new_tokens: int = 64, short_answer: bool = True) -> list[dict]:
    """Greedy answers plus the per-token statistics the confidence scores need.

    Returns per item: ``answer``, ``token_logprobs``, ``token_entropies`` (nats, full vocab) and
    ``logp_yes`` / ``logp_no`` (first-step log-probability mass on yes/no spellings).
    """
    tok = vlm.tokenizer
    texts = [prompt_text(vlm, it["question"], it.get("history", ()), short_answer) for it in items]
    enc = _encode(vlm, texts, list(images), padding_side="left").to(vlm.device)
    end_id = tok.convert_tokens_to_ids(END)
    stop_ids = sorted({end_id, tok.eos_token_id, tok.pad_token_id} - {None})
    out = vlm.model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
        top_k=None, repetition_penalty=1.0, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
        return_dict_in_generate=True, output_logits=True)
    gen = out.sequences[:, enc["input_ids"].shape[1]:]
    logits = torch.stack(out.logits, dim=1).float()            # B, T, V
    logp = torch.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, gen[:, : logp.shape[1], None]).squeeze(-1)
    ent = -(logp.exp() * logp).sum(-1)
    yes_ids = _variant_ids(tok, ["Yes", "yes", " Yes", " yes", "YES"])
    no_ids = _variant_ids(tok, ["No", "no", " No", " no", "NO"])
    lp_yes = torch.logsumexp(logp[:, 0, yes_ids], -1)
    lp_no = torch.logsumexp(logp[:, 0, no_ids], -1)
    max_logit = logits.max(-1).values                           # B, T  (max-logit / energy OOD baselines)
    lse = torch.logsumexp(logits, -1)

    results = []
    for b in range(gen.shape[0]):
        ids = gen[b].tolist()
        n = next((i for i, t in enumerate(ids) if t in stop_ids), len(ids))
        keep = max(n, 1)  # empty answers still get one token of evidence (the stop token)
        results.append({
            "answer": tok.decode(ids[:n], skip_special_tokens=True).strip(),
            "token_logprobs": [round(x, 5) for x in tok_lp[b, :keep].tolist()],
            "token_entropies": [round(x, 5) for x in ent[b, :keep].tolist()],
            "token_max_logits": [round(x, 4) for x in max_logit[b, :keep].tolist()],
            "token_logsumexp": [round(x, 4) for x in lse[b, :keep].tolist()],
            "logp_yes": float(lp_yes[b]), "logp_no": float(lp_no[b]),
            "n_tokens": n, "truncated": n == len(ids),
        })
    return results
