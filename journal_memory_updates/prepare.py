"""HPC-only source audit, conservative grouping, and a model-free descriptor for dry runs."""
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DATA = Path("private/data")
COS = np.cos(np.pi * np.outer(np.arange(8), np.arange(32) + .5) / 32)


def plantwild():
    with zipfile.ZipFile(DATA / "plantwild.zip") as archive:
        urls = json.loads(archive.read("plantwild/url_record.json"))
        labels = dict(line.split(" ", 1) for line in archive.read("plantwild/classes.txt").decode().splitlines())
        for line in archive.read("plantwild/trainval.txt").decode().splitlines():
            rel, cid, split = line.rsplit("=", 2)
            file = "plantwild/images/" + rel
            label = labels[cid]
            host = "bell pepper" if label.startswith("bell pepper") else label.split()[0]
            if host == "grapevine":
                host = "grape"
            yield file, label, host, ("test", "train", "val")[int(split)], urls.get(file), archive.read(file)


def paddy():
    import pyarrow.parquet as pq
    for file in sorted((DATA / "data").glob("*.parquet")):
        part = pq.ParquetFile(file)
        classes = json.loads(part.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        for batch in part.iter_batches(64):
            for row in batch.to_pylist():
                image = row["image"]
                yield image["path"], classes[row["label"]], "rice", "", None, image["bytes"]


def descriptor(image):
    # No pretrained weights. Concatenate colour, texture and spatial edge histograms.
    small = image.resize((64, 64))
    rgb = np.array(small, dtype=float)
    hsv = np.array(small.convert("HSV"), dtype=int)
    grey = rgb.mean(axis=2)
    dy, dx = np.gradient(grey)
    direction = np.floor(np.mod(np.arctan2(dy, dx), np.pi)*9/np.pi).astype(int) % 9
    magnitude = np.hypot(dy, dx)
    hist = []
    for y in (0, 32):
        for x in (0, 32):
            sl = np.s_[y:y+32, x:x+32]
            codes = (hsv[sl][..., 0]//16)*4 + hsv[sl][..., 1]//64
            colours = np.bincount(codes.ravel(), minlength=64)
            edges = np.bincount(direction[sl].ravel(), weights=magnitude[sl].ravel(), minlength=9)
            for values in (colours, edges):
                hist.extend(np.sqrt(values / max(values.sum(), 1)))
    v = np.array(hist, dtype=np.float32)
    return v / np.linalg.norm(v)


def encode(raw):
    with Image.open(io.BytesIO(raw)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
        grey = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        coeff = COS @ np.asarray(grey) @ COS.T
        phash = int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), "big")
        return pixel_hash, phash, descriptor(image)


def group(records):
    # Seven disjoint hash parts ensure all pairs within six bits share at least one part.
    parents = list(range(len(records)))
    def root(a):
        while parents[a] != a:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a

    def join(a, b):
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)

    buckets = {}
    exact = {}
    flags = []
    for i, row in enumerate(records):
        for key in ("pixel", "source"):
            if row[key]:
                join(i, exact.setdefault((key, row[key]), i))
        value = row["hash"]
        candidates = set()
        for shift in range(0, 63, 9):
            bucket = buckets.setdefault((shift, (value >> shift) & 511), [])
            candidates.update(bucket)
            bucket.append(i)
        for j in sorted(candidates):
            dist = (value ^ records[j]["hash"]).bit_count()
            if dist <= 6:
                join(i, j)
                flags.append((i, j, dist))
    return [root(i) for i in range(len(records))], flags


def process(name, source, expected):
    rows, features, skipped = [], [], []
    for file, label, host, split, url, raw in source():
        try:
            pixel, phash, vec = encode(raw)
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            skipped.append((file, type(e).__name__))
            continue
        rows.append(dict(file=file, label=label, host=host, split=split, pixel=pixel, hash=phash,
                         source=hashlib.sha256(url.encode()).hexdigest() if url and url.startswith("http") else None))
        features.append(vec)
        if len(rows) % 3000 == 0:
            print(name, len(rows))
    if len(rows) + len(skipped) != expected or len({r["file"] for r in rows}) != len(rows):
        raise ValueError(f"{name}: invalid source count {len(rows)}, skipped {len(skipped)}")
    groups, flags = group(rows)
    chosen = {}
    labels = {}
    for i, (g, row) in enumerate(zip(groups, rows)):
        row["group"] = g
        labels.setdefault(g, set()).add(row["label"])
        order = ("test", "val", "train", "").index(row["split"])
        chosen[g] = min(chosen.get(g, (4, "", -1)), (order, row["file"], i))
    keep = sorted(i for g, (_, _, i) in chosen.items() if len(labels[g]) == 1)
    if name == "paddy":
        shuffle = np.random.default_rng(20261216).permutation(keep)
        for part, ids in zip(("train", "val", "test"), np.split(shuffle, [len(keep)*3//5, len(keep)*4//5])):
            for i in ids:
                rows[i]["split"] = part
    for i in keep:
        rows[i]["keep"] = True
    folder = Path("private") / name
    folder.mkdir(exist_ok=True)
    (folder / "records.json").write_text(json.dumps(rows))
    (folder / "flags.json").write_text(json.dumps(flags))
    np.save(folder / "colour.npy", np.stack(features))
    counts = {label: dict(Counter(rows[i]["split"] for i in keep if rows[i]["label"] == label))
              for label in sorted(set(r["label"] for r in rows))}
    report = dict(source=expected, read=len(rows), skipped=skipped, flagged=len(flags), kept=len(keep),
                  conflicts=sum(len(v)>1 for v in labels.values()), classes=counts,
                  manifest=hashlib.sha256((folder / "records.json").read_bytes()).hexdigest())
    print(name, {k:v for k,v in report.items() if k != "classes"})
    tmp = Path("results") / (name + "_counts.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(tmp.with_suffix(".json"))


if __name__ == "__main__":
    process("plantwild", plantwild, 18542)
    process("paddy", paddy, 10407)
