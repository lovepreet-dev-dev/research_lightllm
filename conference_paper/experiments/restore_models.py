"""Download the three pinned public models into the Hugging Face cache. Run only through jobs/restore.sh, which needs
RESTORE_CONFIRMED=yes from the project owner (about 5 GB). No remote code, no token.

The cache and the models were emptied on 2026-12-14. A download by commit hash does not write refs/main, and offline
loading by repository name needs it, so it is written here.
"""
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

from common import OUT, write_text

MODELS = {     # same revisions as journal_memory_updates/weights.py
    "facebook/dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "OpenGVLab/InternVL3-1B-hf": "014c0583a0d4bedf29fbe2dbff4f865eb998e171",
}
FILES = ["*.json", "model*.safetensors", "*.txt", "*.jinja"]


def main() -> None:
    if os.environ.get("RESTORE_CONFIRMED") != "yes":
        raise SystemExit("not confirmed: submit with RESTORE_CONFIRMED=yes")
    report = {}
    for repo, revision in MODELS.items():
        folder = Path(snapshot_download(repo, revision=revision, token=False, allow_patterns=FILES))
        ref = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "refs/main"
        if ref.exists() and ref.read_text().strip() != revision:
            raise SystemExit(f"{ref} already points to another revision; nothing changed")
        write_text(ref, revision)
        weights = {}
        for file in sorted(folder.glob("*.safetensors")):
            sha = hashlib.sha256()
            with file.open("rb") as f:
                while chunk := f.read(1 << 24):
                    sha.update(chunk)
            digest = sha.hexdigest()
            blob = file.resolve().name           # large files are stored under their published SHA-256
            if len(blob) == 64 and blob != digest:
                raise SystemExit(f"{file}: checksum mismatch, do not use this file")
            weights[file.name] = digest
        if not weights:
            raise SystemExit(f"{repo}: no weights downloaded")
        report[repo] = {"revision": revision, "sha256": weights}
        print(repo, revision, weights, flush=True)
    write_text(OUT / "rebuild/models.json", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
