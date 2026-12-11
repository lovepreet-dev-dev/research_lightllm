"""Plan 14, Addendum C3: phi-4 judge of the endpoint prediction files (GPU, workq; idempotent).

Grades
  vqa    open VQA-Bench answers, with plan 07's prompt unchanged;
  items  image-level naming answers ("What is the name of the pest or disease in the picture?"), reference = the
         category's canonical gold name plus its other gold names; the memory's top-1 name is graded the same way.
Controls: gold references (should be ~100%) and shuffled references (should be low), for both prompts.
Output: outputs/f14_judge/<tag>/<setting>/<prediction file stem>.judge.jsonl with {id, p_correct} per graded row,
where tag = f14 (InternVL3-1B), f14_q3b (Qwen2.5-VL-3B) or f14_i2b (InternVL3-2B); memtop1/<fold>/items_full.judge.jsonl; controls/*.
"""
import argparse
import glob
import json
import os
import random
from pathlib import Path

PROMPT_VQA = ("You are grading answers to questions about crop pests and plant diseases.\n"
              "Question: {q}\nReference answer: {ref}\nCandidate answer: {cand}\n"
              "Is the candidate answer correct, i.e. does it give the same key information as the reference? "
              "Synonyms, common vs. scientific names and minor wording differences are acceptable; "
              "missing or contradicting the key fact is not. Answer only Yes or No.")
PROMPT_NAME = ("You are grading answers to questions about crop pests and plant diseases.\n"
               "Question: {q}\nReference answer: {ref}\nCandidate answer: {cand}\n"
               "Does the candidate answer name the same pest or disease as the reference? "
               "Synonyms, common vs. scientific names and minor wording differences are acceptable; "
               "a different pest or disease, or only a broader group, is not. Answer only Yes or No.")
NAME_Q = "What is the name of the pest or disease in the picture?"
ROOTS = {"f14": "outputs/f14", "f14_q3b": "outputs/f14_q3b", "f14_i2b": "outputs/f14_i2b"}
VQA_GLOBS = ["fold[0-9]/sft_s[0-9]_vqa_none.jsonl", "fold[0-9]/sft_s[0-9]_vqa_full_raw.jsonl",
             "fold[0-9]/candx_s[0-9]_vqa_full_candx.jsonl", "fold[0-9]/candx0_s[0-9]_vqa_full_candx.jsonl",
             "full/sft_s[0-9]_vqa_none.jsonl", "full/candx_s[0-9]_vqa_all_candx.jsonl"]
ITEM_GLOBS = ["fold[0-9]/sft_s[0-9]_items_none.jsonl", "fold[0-9]/sft_s[0-9]_items_full_raw.jsonl",
              "fold[0-9]/sft_s[0-9]_items_full_candx.jsonl", "fold[0-9]/candx_s[0-9]_items_full_candx.jsonl",
              "fold[0-9]/candx0_s[0-9]_items_full_candx.jsonl"]


def jl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def reference_name(cat: str, gold: dict, canon: dict) -> str:
    """Canonical name first, then the other gold names (deduplicated, case-insensitive)."""
    names, seen = [], set()
    for n in [canon.get(cat, "")] + list(gold.get(cat) or []):
        n = (n or "").strip()
        if n and n.lower() not in seen:
            names.append(n); seen.add(n.lower())   # noqa: E702
    if not names:
        names = [cat.replace("_", " ")]
    return names[0] + (f" (also called: {'; '.join(names[1:])})" if len(names) > 1 else "")


def discover(roots: dict, out: Path) -> list[tuple[str, Path, Path]]:
    """(kind, prediction file, judge output) for every existing endpoint file, sorted."""
    jobs = []
    for tag, root in roots.items():
        for kind, globs in (("vqa", VQA_GLOBS), ("items", ITEM_GLOBS)):
            for g in globs:
                for f in sorted(glob.glob(os.path.join(root, g))):
                    rel = Path(f).relative_to(root)
                    jobs.append((kind, Path(f), out / tag / rel.parent / (rel.stem + ".judge.jsonl")))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="microsoft/phi-4")
    ap.add_argument("--out", default="outputs/f14_judge")
    ap.add_argument("--cache", default="cache/f14")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    from agrivlm.vlm import claim_gpu
    claim_gpu()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from agrivlm.data import load_vqa_bench

    out, cache = Path(a.out), Path(a.cache)
    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    gt_open = [g for g in gt if g["answer_type"] == "OPEN"]
    names = json.loads((cache / "names.json").read_text())
    gold, canon = names.get("gold", {}), names.get("canonical", {})

    tok = AutoTokenizer.from_pretrained(a.judge); tok.padding_side = "left"   # noqa: E702
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16, device_map="cuda").eval()
    yes = list({tok("Yes", add_special_tokens=False)["input_ids"][0], tok(" Yes", add_special_tokens=False)["input_ids"][0]})
    no = list({tok("No", add_special_tokens=False)["input_ids"][0], tok(" No", add_special_tokens=False)["input_ids"][0]})

    @torch.no_grad()
    def judge(prompts: list[str]) -> list[float]:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # similar lengths per batch
        probs = [0.0] * len(prompts)
        for s in range(0, len(order), a.batch_size):
            idx = order[s: s + a.batch_size]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], tokenize=False,
                                             add_generation_prompt=True) for i in idx]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            lp = torch.log_softmax(model(**enc).logits[:, -1].float(), -1)
            p = torch.sigmoid(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)).tolist()
            for i, pi in zip(idx, p):
                probs[i] = pi
        return probs

    def write(dst: Path, ids: list, probs: list[float], label: str) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text("".join(json.dumps({"id": i, "p_correct": round(p, 5)}) + "\n" for i, p in zip(ids, probs)))
        tmp.rename(dst)
        print(f"{label}: judged correct {sum(p > 0.5 for p in probs) / max(1, len(probs)):.3f} (n {len(probs)})", flush=True)

    def vqa_prompts(answers: dict) -> tuple[list, list[str]]:
        ids = [g["question_id"] for g in gt_open]
        return ids, [PROMPT_VQA.format(q=g["question"], ref=g["answer"], cand=answers.get(g["question_id"], ""))
                     for g in gt_open]

    def item_prompts(rows: list[dict], answer_key: str = "answer") -> tuple[list, list[str]]:
        return ([r["item_id"] for r in rows],
                [PROMPT_NAME.format(q=NAME_Q, ref=reference_name(r["category"], gold, canon), cand=r[answer_key])
                 for r in rows])

    # controls (sanity of the judge and of the naming prompt)
    rng = random.Random(0)
    ctl = out / "controls"
    if not (ctl / "vqa_reference.judge.jsonl").exists():
        ids, pr = vqa_prompts({g["question_id"]: g["answer"] for g in gt_open})
        write(ctl / "vqa_reference.judge.jsonl", ids, judge(pr), "control vqa gold")
    if not (ctl / "vqa_shuffled.judge.jsonl").exists():
        perm = [g["answer"] for g in gt_open]; rng.shuffle(perm)   # noqa: E702
        ids, pr = vqa_prompts({g["question_id"]: p for g, p in zip(gt_open, perm)})
        write(ctl / "vqa_shuffled.judge.jsonl", ids, judge(pr), "control vqa shuffled")
    items0 = jl(cache / "items_fold0.jsonl")
    cats = sorted({r["category"] for r in items0})
    if not (ctl / "name_reference.judge.jsonl").exists():
        rows = [{**r, "answer": canon.get(r["category"]) or reference_name(r["category"], gold, canon)} for r in items0]
        ids, pr = item_prompts(rows)
        write(ctl / "name_reference.judge.jsonl", ids, judge(pr), "control name gold")
    if not (ctl / "name_shuffled.judge.jsonl").exists():
        rows = []
        for r in items0:
            other = rng.choice([c for c in cats if c != r["category"]])
            rows.append({**r, "answer": canon.get(other) or other.replace("_", " ")})
        ids, pr = item_prompts(rows)
        write(ctl / "name_shuffled.judge.jsonl", ids, judge(pr), "control name shuffled")

    # memory top-1 name (same for every backbone), full memory, per fold
    for f in sorted(glob.glob(str(cache / "items_fold[0-9].jsonl"))):
        s = Path(f).stem.split("_")[1]
        dst = out / "memtop1" / s / "items_full.judge.jsonl"
        ctx = cache / "ctx" / f"items_{s}_full_candx.jsonl"
        if dst.exists() or not ctx.exists():
            continue
        cx = {x["item_id"]: x for x in jl(ctx)}
        rows = [{**r, "answer": (cx[r["item_id"]].get("candidates") or [{"name": ""}])[0]["name"]}
                for r in jl(f) if r["item_id"] in cx]
        ids, pr = item_prompts(rows)
        write(dst, ids, judge(pr), f"memory top-1 {s}")

    for kind, f, dst in discover(ROOTS, out):
        if dst.exists():
            continue
        rows = jl(f)
        if kind == "vqa":
            ids, pr = vqa_prompts({r["question_id"]: r.get("answer", "") for r in rows})
        else:
            ids, pr = item_prompts([{**r, "answer": r.get("answer", "")} for r in rows])
        write(dst, ids, judge(pr), str(f))


if __name__ == "__main__":
    main()
