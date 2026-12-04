"""Paper 2, C1 (workq): AgMMU MCQ accuracy of one model under each input condition (modality ablation).
Loads the model once and writes one prediction file per condition, with the full letter distribution
(used later by the adaptive-fusion gate, C2).

  python future/11_agmmu_ctx/eval_ctx.py --model OpenGVLab/InternVL3-1B-hf --out-dir outputs/p2/c1/zs_1b

Conditions (prompt templates fixed before any result):
  image      images + question + options                       (no context)
  grower     image + grower's free-text background
  meta       image + species, place, date
  weather    image + 14-day weather summary
  orig       image + AgMMU's own background block (= grower + meta, the setting of paper 1)
  all        image + grower + meta + weather
  text_all   grower + meta + weather, NO image
  text_none  question + options only, NO image (answer-prior baseline)
A condition whose context is missing for a question falls back to the question without it, and the row
records which context parts were present (has_grower / has_meta / has_weather).
"""
import argparse
import json
import time
from pathlib import Path

CONDS = ["image", "grower", "meta", "weather", "orig", "all", "text_all", "text_none"]


def context_parts(c: dict) -> dict:
    meta = []
    if c.get("species"):
        meta.append(f"Species: {c['species']}.")
    if c.get("state") and c["state"] not in ("None", "Outside United States"):
        place = f"{c['county']}, {c['state']}" if c.get("county") not in (None, "None") else c["state"]
        meta.append(f"Location: {place}.")
    if c.get("time"):
        meta.append(f"Date: {c['time'][:10]}.")
    return {"grower": f"Background from the grower: {c['grower_text']}" if c.get("grower_text") else None,
            "meta": " ".join(meta) or None, "weather": c.get("weather_text")}


def build_prompt(row: dict, parts: dict, cond: str) -> str:
    use = {"image": [], "text_none": [], "grower": ["grower"], "meta": ["meta"], "weather": ["weather"],
           "all": ["grower", "meta", "weather"], "text_all": ["grower", "meta", "weather"]}.get(cond)
    if cond == "orig":
        ctx = [row["background"].strip()]
    else:
        ctx = [parts[k] for k in use if parts[k]]
    opts = "\n".join(f"{L}. {o}" for L, o in zip("ABCD", row["options"]))
    head = ("\n".join(ctx) + "\n") if ctx else ""
    return f"{head}{row['question'].strip()}\n{opts}\nAnswer with the option's letter from the given choices directly."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data", default="~/data/agmmu")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", default=",".join(CONDS))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-patches", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu only for cpuq smoke tests")
    a = ap.parse_args()

    import torch

    from agrivlm.vlm import claim_gpu
    if a.device == "cuda":
        claim_gpu()
    from PIL import Image, ImageFile

    from agrivlm.data import LETTERS, load_agmmu_mcq
    from agrivlm.vlm import load_image, load_vlm, mcq_letter_probs
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    def readable(p):
        try:
            with Image.open(p) as im:
                im.convert("RGB").load()
            return True
        except Exception:                                    # noqa: BLE001
            return False

    ctx = json.loads((Path(a.data).expanduser() / "agmmu_ctx.json").read_text())
    rows = []
    for r in load_agmmu_mcq(a.data):           # same question set and image rule as paper 1 (eval_agmmu.py)
        r["images"] = [p for p in r["images"] if readable(p)][: a.max_images]
        if r["images"]:
            r["parts"] = context_parts(ctx[str(r["faq_id"])])
            rows.append(r)
    rows = rows[: a.limit]
    print(f"{len(rows)} questions", flush=True)
    vlm = load_vlm(a.model, adapter=a.adapter, max_patches=a.max_patches, max_pixels=256 * 28 * 28, device=a.device,
                   dtype=torch.bfloat16 if a.device == "cuda" else torch.float32)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for cond in a.conditions.split(","):
        f_out = out / (f"{cond}.jsonl" if a.limit is None else f"smoke{a.limit}_{cond}.jsonl")
        if f_out.exists():
            print(f"skip {cond}"); continue
        t0, hits, lines = time.time(), 0, []
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i: i + a.batch_size]
            ims = [[] if cond.startswith("text") else [load_image(p) for p in r["images"]] for r in batch]
            probs = mcq_letter_probs(vlm, [build_prompt(r, r["parts"], cond) for r in batch], ims)
            for r, p in zip(batch, probs.tolist()):
                pred = LETTERS[max(range(4), key=lambda k: p[k])]
                hits += pred == r["answer"]
                lines.append(json.dumps({"question_id": r["question_id"], "faq_id": r["faq_id"], "qtype": r["qtype"],
                                         "answer": r["answer"], "pred": pred, "correct": int(pred == r["answer"]),
                                         "probs": p, **{f"has_{k}": v is not None for k, v in r["parts"].items()}}))
        tmp = f_out.with_suffix(".tmp"); tmp.write_text("\n".join(lines) + "\n"); tmp.rename(f_out)
        summary[cond] = {"acc": hits / len(rows), "n": len(rows), "seconds": time.time() - t0}
        print(f"{cond:<10} acc {hits / len(rows):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    if a.limit is None:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
