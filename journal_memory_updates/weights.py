"""Only run after the project owner confirms restoration. No remote model code."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS = {
    "dino": ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"),
    "clip": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"),
    "internvl": ("OpenGVLab/InternVL3-1B-hf", "014c0583a0d4bedf29fbe2dbff4f865eb998e171"),
}


def restore():
    for key, (repo, revision) in MODELS.items():
        folder = Path("private/models") / key
        snapshot_download(repo, revision=revision, local_dir=folder, token=False,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        with (folder / "model.safetensors").open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        out = Path("results") / f"model_{key}.tmp"
        out.write_text(json.dumps(dict(repository=repo, revision=revision, sha256=sha), indent=2)+"\n")
        out.replace(out.with_suffix(".json"))


if __name__ == "__main__":
    restore()
