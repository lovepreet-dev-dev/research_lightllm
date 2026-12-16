"""Feature acquisition only. Never read an evaluation outcome or train a model."""
if __name__ == "__main__":
    from agrivlm.vlm import claim_gpu
    claim_gpu()

import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from prepare import plantwild, paddy


def encoder(name):
    if name == "student":
        from agrivlm.vlm import load_vlm
        folder = Path.home() / "agrivlm/ckpt/f09/split2/sft_s0/model"
        vlm = load_vlm(str(folder))
        model = vlm.model.model.vision_tower
        processor = vlm.processor.image_processor
        extract = lambda x: model(pixel_values=x).last_hidden_state[:, 1:].float().mean(1)
    else:
        from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection
        folder = Path("private/models") / name
        processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
        cls = CLIPVisionModelWithProjection if name == "clip" else AutoModel
        model = cls.from_pretrained(folder, local_files_only=True, dtype=torch.float32).eval().cuda()
        if name == "clip":
            extract = lambda x: model(pixel_values=x).image_embeds
        else:
            extract = lambda x: model(pixel_values=x).last_hidden_state[:, 0]
    with (folder / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    def embed(images):
        x = processor(images=images, return_tensors="pt").pixel_values.to("cuda", model.dtype)
        features = torch.nn.functional.normalize(extract(x).float(), dim=1)
        return features.cpu().numpy()
    return embed, digest


@torch.inference_mode()
def collect(name):
    embed, weights = encoder(name)
    for dataset, source in (("paddy", paddy), ("plantwild", plantwild)):
        start = time.monotonic()
        folder = Path("private") / dataset
        raw = (folder / "records.json").read_bytes()
        rows = json.loads(raw)
        selected = {r["file"]:i for i,r in enumerate(rows)
                    if name != "student" or (r.get("keep") and r["split"] == "train")}
        done, pending, images = set(), [], []
        matrix = None
        for file, _, _, _, _, payload in source():
            if file not in selected:
                continue
            i = selected[file]
            with Image.open(io.BytesIO(payload)) as original:
                im = ImageOps.exif_transpose(original).convert("RGB")
            if i in done or hashlib.sha256(im.tobytes()).hexdigest() != rows[i]["pixel"]:
                raise ValueError("Source order or pixels changed")
            pending.append(i)
            images.append(im)
            done.add(i)
            if len(images) == 16 or len(done) == len(selected):
                batch = embed(images)
                if matrix is None:
                    matrix = np.zeros((len(rows), batch.shape[1]), dtype=np.float32)
                    np.testing.assert_allclose(embed(images[::-1])[::-1], batch, atol=.002)
                    print("Batch order smoke test passed", dataset, batch.shape)
                if not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-4):
                    raise ValueError("Invalid embedding")
                matrix[pending] = batch
                pending, images = [], []
                if len(done) % 1024 == 0:
                    print(dataset, len(done), round(time.monotonic()-start, 1))
        if done != set(selected.values()) or pending or matrix is None:
            raise ValueError("Incomplete feature matrix")
        report = dict(dataset=dataset, encoder=name, train_only=name=="student", images=len(done),
                      model_sha256=weights, records_sha256=hashlib.sha256(raw).hexdigest(),
                      features_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                      seconds=round(time.monotonic()-start, 3), gpu=torch.cuda.get_device_name(),
                      peak_bytes=torch.cuda.max_memory_allocated(), torch=str(torch.__version__))
        print(report)
        tmp = folder / (name + ".tmp")
        with tmp.open("wb") as f:
            np.save(f, matrix)
        tmp.replace(folder / (name + ".npy"))
        result = Path("results") / f"features_{dataset}_{name}.tmp"
        result.write_text(json.dumps(report, indent=2)+"\n")
        result.replace(result.with_suffix(".json"))


if __name__ == "__main__":
    if sys.argv[1:] not in (["student"], ["dino"], ["clip"]):
        raise SystemExit("Choose student, dino or clip")
    collect(sys.argv[1])
