"""E0: verify teacher and student tokenizers agree on the shared Qwen2 vocabulary prefix,
which token-level KD (`agrivlm.distill.losses`) relies on. Downloads tokenizer files only.

  python scripts/check_tokenizers.py [--teacher ...] [--student ...] [--prefix 151665]
"""
import argparse
import sys

from transformers import AutoTokenizer

SAMPLES = [
    "What disease is shown on this tomato leaf?",
    "Late blight (Phytophthora infestans): water-soaked lesions, white mould underneath.",
    "该叶片出现了锈病症状。",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--student", default="OpenGVLab/InternVL2_5-1B")
    ap.add_argument("--prefix", type=int, default=151665)
    a = ap.parse_args()

    t = AutoTokenizer.from_pretrained(a.teacher)
    s = AutoTokenizer.from_pretrained(a.student, trust_remote_code=True)
    tv, sv = t.get_vocab(), s.get_vocab()
    print(f"teacher {a.teacher}: {type(t).__name__}, len={len(t)}, vocab={len(tv)}")
    print(f"student {a.student}: {type(s).__name__}, len={len(s)}, vocab={len(sv)}")

    t_inv = {i: tok for tok, i in tv.items()}
    s_inv = {i: tok for tok, i in sv.items()}
    mism = [i for i in range(a.prefix) if t_inv.get(i) != s_inv.get(i)]
    print(f"ids 0..{a.prefix - 1}: {len(mism)} mismatches" + (f", first {mism[:10]}" if mism else ""))
    for i in mism[:5]:
        print(f"  id {i}: teacher={t_inv.get(i)!r} student={s_inv.get(i)!r}")

    enc_ok = True
    for text in SAMPLES:
        te, se = t(text)["input_ids"], s(text)["input_ids"]
        same = te == se
        enc_ok &= same
        print(f"encode {'OK  ' if same else 'DIFF'} {text[:40]!r} -> {len(te)} / {len(se)} tokens")

    extra = sorted(i for i in s_inv if i >= a.prefix)
    print(f"student-only ids >= {a.prefix}: {len(extra)} -> {[s_inv[i] for i in extra[:12]]}")
    ok = not mism and enc_ok
    print("RESULT:", "PASS — shared prefix aligned" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
