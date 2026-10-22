"""CPU check (cpuq): prompt length incl. image tokens per processor on all test images.

Guards against OOM from an uncapped image resolution.
"""
from pathlib import Path

from agrivlm.data import load_vqa_bench
from agrivlm.vlm import VLM, _encode, load_image, load_processor, prompt_text


def main() -> None:
    root = Path("~/data/agri_llava/vqa").expanduser()
    rows = load_vqa_bench(root / "agri_llava_vqa_test_question.jsonl", root / "agri_llava_vqa_test_answer.json")
    imgs = sorted({r["image"] for r in rows})
    for name in ["Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct", "OpenGVLab/InternVL3-1B-hf"]:
        proc, fam, kw = load_processor(name)
        vlm = VLM(name=name, model=None, processor=proc, family=fam, image_kwargs=kw)
        lens = [_encode(vlm, [prompt_text(vlm, "What is this?")], [load_image(root / "images" / im)], "left")
                ["input_ids"].shape[1] for im in imgs]
        print(f"{name}: prompt tokens over {len(lens)} test images: min {min(lens)} "
              f"mean {sum(lens) / len(lens):.0f} max {max(lens)}")


if __name__ == "__main__":
    main()
