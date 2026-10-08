"""E0 — verify that token-level KD between teacher and student is valid.

Offline KD compares the teacher's and the student's next-token distributions token by
token, which is only meaningful if both tokenize every answer identically and token id
i means the same string in both. This loads the two tokenizers only (a few MB, runs on
the laptop) and checks:

1. ids 0 .. shared_vocab-1 decode to the same token in both;
2. every training answer (+ end-of-turn) encodes to the same id sequence in both.

Exit code 0 = safe to distil; 1 = mismatches (listed in the report).

    python scripts/check_tokenizers.py --train-file data/processed/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys

from agrivlm.data import read_jsonl
from agrivlm.models.base import answer_token_ids
from agrivlm.utils import parse_args

SHARED_VOCAB = 151_665
END_OF_TURN = "<|im_end|>"


def compare_vocab(t_tok, s_tok, shared_vocab: int) -> list[int]:
    t_ids = t_tok.convert_ids_to_tokens(list(range(shared_vocab)))
    s_ids = s_tok.convert_ids_to_tokens(list(range(shared_vocab)))
    return [i for i, (a, b) in enumerate(zip(t_ids, s_ids)) if a != b]


def compare_answers(t_tok, s_tok, answers: list[str]) -> list[dict]:
    bad = []
    for a in answers:
        t, s = answer_token_ids(t_tok, a, END_OF_TURN), answer_token_ids(s_tok, a, END_OF_TURN)
        if t != s:
            bad.append({"answer": a, "teacher": t, "student": s})
    return bad


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--student", default="OpenGVLab/InternVL2_5-1B")
    p.add_argument("--train-file", default="data/processed/train.jsonl")
    p.add_argument("--shared-vocab", type=int, default=SHARED_VOCAB)
    p.add_argument("--out", default="outputs/checks/tokenizers.json")
    return p


def main(argv=None) -> int:
    args = parse_args(build_parser(), argv)
    from transformers import AutoTokenizer
    t_tok = AutoTokenizer.from_pretrained(args.teacher)
    s_tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True, use_fast=False)
    vocab_bad = compare_vocab(t_tok, s_tok, args.shared_vocab)
    answers = sorted({r["answer"] for r in read_jsonl(args.train_file)})
    answer_bad = compare_answers(t_tok, s_tok, answers)
    report = {"teacher_len": len(t_tok), "student_len": len(s_tok),
              "shared_vocab": args.shared_vocab, "vocab_mismatches": len(vocab_bad),
              "first_vocab_mismatches": vocab_bad[:20], "answers_checked": len(answers),
              "answer_mismatches": len(answer_bad), "examples": answer_bad[:20]}
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=1))
    ok = not vocab_bad and not answer_bad
    print("OK: token-level KD is valid" if ok else "MISMATCH: see report before distilling")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
