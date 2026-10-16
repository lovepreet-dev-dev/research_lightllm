"""Pieces shared by the teacher and student wrappers.

Every wrapper exposes the same small interface, so training, caching, prediction and
benchmarking code never needs to know which model it is driving:

* ``encode(row, with_answer)`` -> dict with ``input_ids``, ``labels`` (prompt = -100),
  ``answer_ids`` (answer tokens + end-of-turn) and model-specific vision inputs;
* ``collate(encoded_list)`` -> a batch on the model's device;
* ``answer_logits(batch)`` -> (logits (B, La, V), labels (B, La), mask (B, La)) for the
  answer tokens only — computing the 152k-way softmax over prompt and image tokens
  would waste most of the memory;
* ``generate(row, max_new_tokens)`` -> answer text plus the per-token log-probabilities
  and first-token yes/no logits that the confidence scores need.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from agrivlm.distill.losses import IGNORE_INDEX

YES_WORDS = ("Yes", "yes", "YES")
NO_WORDS = ("No", "no", "NO")


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(precision: str, device: torch.device) -> torch.dtype:
    """Compute dtype for a precision name. int8/int4 still compute in 16-bit."""
    if precision == "fp32":
        return torch.float32
    if precision == "fp16" or (device.type == "mps" and precision in {"bf16", "int8", "int4"}):
        return torch.float16
    if precision in {"bf16", "int8", "int4"}:
        return torch.bfloat16
    raise ValueError(f"unknown precision {precision!r}")


def first_token_ids(tokenizer, words: Sequence[str]) -> list[int]:
    """Id of the first token of each word, deduplicated (answers start right after
    "assistant\\n", so no leading space)."""
    ids = []
    for w in words:
        toks = tokenizer(w, add_special_tokens=False)["input_ids"]
        if toks and toks[0] not in ids:
            ids.append(toks[0])
    return ids


def answer_token_ids(tokenizer, answer: str, end_token: str) -> list[int]:
    """Token ids of the answer followed by the end-of-turn token."""
    ids = tokenizer(answer.strip(), add_special_tokens=False)["input_ids"]
    end = tokenizer.convert_tokens_to_ids(end_token)
    if end is None or end == getattr(tokenizer, "unk_token_id", -1):
        raise ValueError(f"tokenizer has no {end_token!r} token")
    return list(ids) + [end]


def gather_answer_positions(states: torch.Tensor, labels: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick the positions that predict answer tokens, left-aligned and padded.

    ``states`` (B, N, D) are per-position hidden states or logits of a causal LM and
    ``labels`` (B, N) the unshifted labels (-100 outside the answer). Position t
    predicts token t+1, so the states at t where labels[t+1] != -100 are kept.
    Returns states (B, La, D), labels (B, La) padded with -100, and the mask.
    """
    shifted = labels[:, 1:]
    keep = shifted.ne(IGNORE_INDEX)
    lengths = keep.sum(-1)
    la = max(int(lengths.max()) if lengths.numel() else 0, 1)
    b, _, d = states.shape
    out = states.new_zeros(b, la, d)
    out_labels = labels.new_full((b, la), IGNORE_INDEX)
    for i in range(b):
        idx = keep[i].nonzero(as_tuple=True)[0]
        out[i, :idx.numel()] = states[i, :-1][idx]
        out_labels[i, :idx.numel()] = shifted[i][idx]
    return out, out_labels, out_labels.ne(IGNORE_INDEX)


def pad_sequences(seqs: Sequence[torch.Tensor], value: int) -> torch.Tensor:
    """Right-pad 1-D tensors to the same length."""
    n = max(s.numel() for s in seqs)
    out = torch.full((len(seqs), n), value, dtype=seqs[0].dtype)
    for i, s in enumerate(seqs):
        out[i, :s.numel()] = s
    return out


def summarize_generation(new_ids: torch.Tensor, step_logits: Sequence[torch.Tensor],
                         tokenizer, eos_ids: Sequence[int], yes_ids: Sequence[int],
                         no_ids: Sequence[int]) -> dict:
    """Turn one generated sequence into the prediction record.

    ``new_ids`` (T,) are the generated tokens (no prompt) and ``step_logits`` the T
    raw logit vectors that produced them. The answer stops at the first end token.
    Token log-probabilities are recomputed from the raw logits so they are true model
    probabilities, unaffected by any generation-time logits processing.
    """
    ids = new_ids.tolist()
    stop = next((i for i, t in enumerate(ids) if t in set(eos_ids)), len(ids))
    logprobs = []
    for t in range(stop):
        lp = F.log_softmax(step_logits[t].float(), dim=-1)
        logprobs.append(float(lp[ids[t]]))
    first = step_logits[0].float() if len(step_logits) else None
    record = {
        "answer": tokenizer.decode(ids[:stop], skip_special_tokens=True).strip(),
        "n_tokens": stop,
        "token_logprobs": logprobs,
        "first_token": ids[0] if ids else None,
        "logit_yes": float(first[list(yes_ids)].max()) if first is not None and yes_ids else None,
        "logit_no": float(first[list(no_ids)].max()) if first is not None and no_ids else None,
    }
    record["first_is_yes_no"] = bool(ids) and (ids[0] in set(yes_ids) | set(no_ids))
    return record
