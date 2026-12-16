"""Acquire pinned public data only on a CPU worker. Save hashes, never publish photographs."""
import hashlib
import json
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCES = [
    ("uqtwei2/PlantWild", "527a72eb8f00c95e41698bb09d982c7d4625dce3", ["plantwild.zip"]),
    ("PawanKapakayala/paddy-disease-classification", "73abffbd60211062d1622cfe95a6b09ab0198b37",
     ["data/train-00000-of-00002-a929229f3aaf7166.parquet", "data/train-00001-of-00002-4c2a20b9469e90df.parquet"]),
    ("DigiGreen/Crop_Disease_Images", "2b18be861bddeb525c83cf2d7e07eb7f649dfed9", ["annotations.csv"]),
]


def main():
    inventory = []
    errors = []
    for repo, revision, files in SOURCES:
        for name in files:
            print("Retrieving", name)
            try:
                path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision,
                                            local_dir="private/data", token=False))
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if path.suffix == ".zip":
                    with zipfile.ZipFile(path) as archive:
                        print(len(archive.namelist()), archive.namelist()[:5])
                        print([n for n in archive.namelist() if n.endswith((".csv", ".txt", ".json"))][:10])
                if path.suffix == ".parquet":
                    import pyarrow.parquet as pq
                    print(pq.ParquetFile(path).schema)
                inventory.append(dict(repository=repo, revision=revision, file=name, sha256=digest))
            except Exception as error:
                errors.append((name, type(error).__name__, str(error).split("?")[0][:180]))
                print(errors[-1])
    if errors:
        raise SystemExit("Incomplete download")
    tmp = Path("results/sources.tmp")
    tmp.write_text(json.dumps(inventory, indent=2) + "\n")
    tmp.replace("results/sources.json")


if __name__ == "__main__":
    main()
