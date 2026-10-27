"""Plan 07: LLM-judge correctness of open answers on VQA-Bench test (GPU)."""
import argparse
import glob
import json
import random
from pathlib import Path

import torch

PROMPT = ("You are grading answers to questions about crop pests and plant diseases.\n"
          "Question: {q}\nReference answer: {ref}\nCandidate answer: {cand}\n"
          "Is the candidate answer correct, i.e. does it give the same key information as the reference? "
          "Synonyms, common vs. scientific names and minor wording differences are acceptable; "
          "missing or contradicting the key fact is not. Answer only Yes or No.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="microsoft/phi-4")
    ap.add_argument("--out", default="outputs/f07")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    from agrivlm.vlm import claim_gpu
    claim_gpu()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from agrivlm.data import load_vqa_bench
    from agrivlm.eval.agri_vqa import load_predictions

    root = Path("~/data/agri_llava/vqa").expanduser()
    gt = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    open_idx = [i for i, g in enumerate(gt) if g["answer_type"] == "OPEN"]
    tok = AutoTokenizer.from_pretrained(a.judge); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16, device_map="cuda").eval()  # straight to GPU: 32 GB host RAM cap
    yes = [t for t in {tok("Yes", add_special_tokens=False)["input_ids"][0], tok(" Yes", add_special_tokens=False)["input_ids"][0]}]
    no = [t for t in {tok("No", add_special_tokens=False)["input_ids"][0], tok(" No", add_special_tokens=False)["input_ids"][0]}]

    @torch.no_grad()
    def judge(cands):
        probs = []
        for i in range(0, len(open_idx), a.batch_size):
            idx = open_idx[i: i + a.batch_size]
            texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=gt[j]["question"], ref=gt[j]["answer"], cand=cands[j])}],
                                             tokenize=False, add_generation_prompt=True) for j in idx]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            lp = torch.log_softmax(model(**enc).logits[:, -1].float(), -1)
            py, pn = torch.logsumexp(lp[:, yes], -1), torch.logsumexp(lp[:, no], -1)
            probs += torch.sigmoid(py - pn).tolist()
        return probs

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    refs = [g["answer"] for g in gt]
    controls = {"control_reference": refs}
    perm = open_idx[:]; random.Random(0).shuffle(perm)
    shuffled = refs[:]
    for j, k in zip(open_idx, perm):
        shuffled[j] = refs[k]
    controls["control_shuffled"] = shuffled
    files = sorted(glob.glob("outputs/e1/zs_*.jsonl") + ["outputs/e2/teacher.jsonl"]
                   + glob.glob("outputs/e4/*_s[0-9].jsonl") + glob.glob("outputs/e4c/*_s[0-9].jsonl")
                   + glob.glob("outputs/f06/lora_s[0-9].jsonl") + glob.glob("outputs/f06/wise/*_a0.5_vqa.jsonl"))
    todo = dict(controls)
    for f in files:
        todo[f.replace("outputs/", "").replace("/", "__").removesuffix(".jsonl")] = [p["answer"] for p in load_predictions(f)]
    for name, cands in todo.items():
        dst = out / f"{name}.judge.jsonl"
        if dst.exists():
            continue
        p = judge(cands)
        with open(str(dst) + ".tmp", "w") as fh:
            for j, pj in zip(open_idx, p):
                fh.write(json.dumps({"question_id": gt[j]["question_id"], "p_correct": pj}) + "\n")
        Path(str(dst) + ".tmp").rename(dst)
        print(f"{name}: judged accuracy {sum(x > 0.5 for x in p) / len(p):.3f}", flush=True)


if __name__ == "__main__":
    main()
