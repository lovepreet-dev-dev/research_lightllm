"""Fail closed on incomplete output. Only export exact prediction and report paths."""
import hashlib
import json
import math
import platform
import re
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from common import AGRI, CACHE, DATA, FOLDS, OUT, SEEDS, by_key, read_jsonl, write_text

ROOT = AGRI.parent
PROVENANCE = ROOT / "journal_memory_updates/results"
PRIVATE = Path.home() / "journal_memory_updates/private"
GROUPS = ("matched", "plant", "updates")
PARTS = [f"{g}{s}" for g in GROUPS for s in SEEDS] + ["readout"]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(2**20):
            sha.update(block)
    return sha.hexdigest()


def preflight():
    from restore_models import MODELS
    allowed = dict(re.findall(r"^\* (\S+) ([a-f0-9]{40})$", (ROOT / "h100_study/RESTORE.md").read_text(), re.M))
    if MODELS != allowed or len(allowed) != 3:
        raise ValueError("model revisions outside the approved set")
    checks = {DATA / rel.split("agri_llava/", 1)[1] if rel.startswith("data/") else ROOT / rel: sha
              for rel, sha in read(PROVENANCE / "inputs.json").items()
              if rel.startswith(("data/agri_llava/", "agrivlm/outputs/f14/"))}
    checks[PRIVATE / "plantwild/records.json"] = read(PROVENANCE / "plantwild_counts.json")["manifest"]
    checks[PRIVATE / "data/plantwild.zip"] = next(x["sha256"] for x in read(PROVENANCE / "sources.json")
                                                  if x["file"] == "plantwild.zip")
    for path, sha in checks.items():
        if digest(path) != sha:
            raise ValueError(f"source changed: {path}")
    from readout import load_rows
    if len(load_rows("~/data/agmmu", 3)) != 771:
        raise ValueError("AgMMU readable cohort differs from 771")
    checkpoints = {}
    for s in SEEDS:
        path = AGRI / f"ckpt/e4/sft_s{s}/model"
        if not (path / "model.safetensors").is_file():
            checkpoints[s] = "retrain from base"
            continue
        checkpoints[s] = digest(path / "model.safetensors")
        for file in ("model.safetensors", "config.json", "tokenizer_config.json"):
            if not (path / file).stat().st_size:
                raise ValueError(f"e4 seed {s} lacks {file}")
    if "retrain from base" in checkpoints.values():
        if not (DATA / "instruct/agri_llava_instruction_tuning.json").is_file() or not (DATA / "instruct/images").is_dir():
            raise ValueError("Missing e4 seed and instruction data for its reconstruction")
    manifest = dict(commit=(ROOT / "commit").read_text().strip(), python=platform.python_version(),
                    packages={x: version(x) for x in ("torch", "transformers", "numpy", "huggingface_hub", "Pillow")},
                    input_files_checked=len(checks), protocol_sha256=digest(ROOT / "h100_study/PLAN.md"),
                    checkpoints=checkpoints)
    write_text(OUT / "rebuild/run.json", json.dumps(manifest, indent=2))


def prepared():
    report = read(OUT / "rebuild/verify.json")
    if report["pass"] is not True or any(report[f"fold{k}/{v}"]["names"] < .98
                                         for k in FOLDS for v in ("seen", "photo1", "full")):
        raise ValueError("candidate names or ordering drifted")
    pw = AGRI / "cache/conf_pw"
    classes = read(pw / "classes.json")
    turns, items = (read_jsonl(pw / f"{name}.jsonl") for name in ("turns", "items"))
    if (len(classes), sum(not x["healthy"] for x in classes.values()), len(turns), len(items),
        sum(not classes[r["category"]]["healthy"] for r in items)) != (89, 59, 1778, 889, 589):
        raise ValueError("unexpected PlantWild split")
    kept = {r["file"]: r["group"] for r in read(PRIVATE / "plantwild/records.json")
            if r["split"] == "train" and r.get("keep")}
    if len({kept[r["source"]] for r in turns + items}) != len(turns) + len(items):
        raise ValueError("overlap in PlantWild groups")
    for k in FOLDS:
        new = set(read(CACHE / f"onlynew_fold{k}.json"))
        old = set(by_key(read_jsonl(CACHE / f"ctx/train_fold{k}.jsonl"), "uid"))
        for s in SEEDS:
            replay = read(CACHE / f"replay_fold{k}_s{s}.json")
            if not new or new & old or not (new <= set(replay) <= new | old and
                                            len(replay) == len(set(replay)) == 2 * len(new)):
                raise ValueError("replay mismatch")


def expected(part, smoke=False):
    """Predict every filename independently of the drivers, including secondary views."""
    suffix = "_smoke" if smoke else ""
    if part == "readout":
        for name in (["base", "sft_s0"] if smoke else ["base", "sft_s0", "sft_s1", "sft_s2"]):
            yield Path(f"conf_f{suffix}/{name}.jsonl")
        return
    family, s = part[:-1], int(part[-1])
    plant = family == "plant"
    for k in ([0] if smoke else FOLDS):
        folder = Path(("conf_pw" if plant else "conf") + suffix) / f"fold{k}"

        def files(model, ctx, states):
            for v in states:
                tail = "none" if ctx == "none" else f"{v}_{ctx}"
                yield folder / f"{model}_s{s}_items_{tail}.jsonl"
                if not plant and v in ("seen", "full", "none"):
                    yield folder / f"{model}_s{s}_vqa_{tail}.jsonl"
        if family == "matched":
            for m in ("candx", "raft", "var"):
                yield from files(m, "raw" if m == "raft" else "candx", ("seen", "full", "photo1", "fixed1"))
        elif family == "plant":
            yield from files("sft", "none", ["none"])
            yield from files("sft", "candx", ["seen", "full"])
            for m in ("sft", "raft"):
                yield from files(m, "raw", ["seen", "full"])
            for m in ("candx", "candx0", "var"):
                yield from files(m, "candx", ["seen", "full", "five"])
        elif family == "updates":
            for m in ("base", "seq", "replay"):
                yield from files(m, "none", ["none"])
            for m, ctx in (("names", "names"), ("var0", "candx")):
                yield from files(m, ctx, ["seen", "full", "photo1"])
        else:
            raise ValueError(part)


@lru_cache(None)
def reference(dataset, fold, kind):
    if kind == "vqa":
        from agrivlm.data import load_vqa_bench
        return load_vqa_bench(DATA / "vqa/agri_llava_vqa_test_question.jsonl",
                              DATA / "vqa/agri_llava_vqa_test_answer.json")
    return read_jsonl(AGRI / "cache" / dataset / f"items_{fold}.jsonl")


def validate(rel, smoke=False):
    path = AGRI / "outputs" / rel
    rows = read_jsonl(path)
    meta = read(Path(str(path) + ".meta.json"))
    if meta["n"] != len(rows):
        raise ValueError(f"metadata length mismatch {rel}")
    json.dumps(rows, allow_nan=False)
    if rel.parts[0].startswith("conf_f"):
        by_key(rows, "question_id")
        if len(rows) != (8 if smoke else 771):
            raise ValueError(f"readout cohort mismatch {rel}")
        for r in rows:
            for mode in ("none", "aligned", "mismatched"):
                if (len(r["letter"][mode]) != 4 or len(r["text"][mode]) != 4 or len(r["prior"]) != 4 or
                        any(len(v) != 4 or not math.isclose(sum(v), 1, abs_tol=.0001) for v in r["letter"][mode])):
                    raise ValueError(f"invalid options {rel}")
        return
    kind = "items" if "_items_" in rel.name else "vqa"
    ref = reference(rel.parts[0].removesuffix("_smoke"), rel.parts[1], kind)
    key = "item_id" if kind == "items" else "question_id"
    lookup = by_key(ref[:6] if smoke else ref, key)
    if lookup.keys() != by_key(rows, key).keys():
        raise ValueError(f"incomplete or foreign predictions {rel}")
    for row in rows:
        target = lookup[row[key]]
        if (not isinstance(row["answer"], str) or row["category"] != target["category"] or
                (kind == "items" and row["role"] != target["role"])):
            raise ValueError(f"mislabelled row {rel}")


def complete(value):
    if isinstance(value, dict):
        if "missing" in value:
            raise ValueError(value["missing"])
        for child in value.values():
            complete(child)
    elif isinstance(value, list):
        for child in value:
            complete(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite result")


def fit_record(folder, seed):
    """Keep numerical training history without paths, shell logs or private inputs."""
    args = read(folder / "args.json")
    if (args["seed"] != seed or args["limit"] is not None or args["max_steps"] is not None
            or args["epochs"] != (2 if folder.parent.name == "conf_f" else 5)):
        raise ValueError(f"wrong training settings in {folder}")
    keys = ("step", "lr", "elapsed_min", "mem_gib", "loss", "ce", "kd")
    curve = [{k: row[k] for k in keys} for row in read_jsonl(folder / "train_log.jsonl")]
    if (not curve or curve[0]["step"] != 1 or
            any(a["step"] >= b["step"] for a, b in zip(curve, curve[1:])) or
            any(type(v) not in (int, float) or not math.isfinite(v) for r in curve for v in r.values())):
        raise ValueError(f"invalid optimizer history in {folder}")
    settings = ("seed", "epochs", "lr", "warmup", "batch_size", "grad_accum", "cct", "max_patches")
    return {"settings": {k: args[k] for k in settings}, "curve": curve}


def training_history(part):
    fits = {}
    if part == "readout":
        existing = read(OUT / "rebuild/run.json")["checkpoints"]
        for seed in SEEDS:
            name = f"sft_s{seed}"
            if existing[str(seed)] == "retrain from base":
                folder = AGRI / "ckpt/conf_f" / name
                fits[name] = fit_record(folder, seed)
                fits[name]["sha256"] = digest(folder / "model/model.safetensors")
            else:
                fits[name] = {"reused_sha256": existing[str(seed)]}
    else:
        for rel in expected(part):
            if "_items_" not in rel.name:
                continue
            stem = rel.parent / rel.name.split("_items_")[0]
            if str(stem) not in fits:
                fits[str(stem)] = fit_record(AGRI / "ckpt" / stem, int(part[-1]))
        if len(fits) != (15 if part.startswith("matched") else 25):
            raise ValueError(f"wrong number of fits in {part}")
    rel = Path(f"conf/analysis/training_{part}.json")
    write_text(AGRI / "outputs" / rel, json.dumps(fits, indent=1, allow_nan=False))
    return rel


def exports(part):
    if part == "setup":
        for name in ("run", "support", "models", "verify", "folds", "candidate_stats", "context_stats", "plant_stats"):
            yield Path(f"conf/rebuild/{name}.json")
        yield Path("conf/analysis/archive.json")
        return
    if part == "repro":
        yield Path("conf/analysis/reproduction.json")
        return
    if part == "final":
        for name in ("results.json", "report.md", "controls.json", "controls.md"):
            yield Path("conf/analysis") / name
        yield Path("conf_f/analysis.json")
        return
    if part not in PARTS:
        raise ValueError(part)
    for rel in expected(part):
        validate(rel)
        yield rel
        yield Path(str(rel) + ".meta.json")
    yield training_history(part)


def package(part):
    # Publish an immutable list only after every member has passed validation.
    lines = []
    for rel in exports(part):
        path = AGRI / "outputs" / rel
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing/unsafe {rel}")
        if path.suffix == ".json":
            complete(read(path))
        if not re.fullmatch(r"[a-zA-Z0-9_./]+", str(rel)) or ".." in rel.parts:
            raise ValueError(rel)
        lines.append(f"{digest(path)}  {rel}\n")
    write_text(ROOT / f"exports/{part}.sha256", "".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "preflight":
        preflight()
    elif cmd == "prepared":
        prepared()
    elif cmd == "smoke":
        for part in ("matched0", "plant0", "updates0", "readout"):
            for rel in expected(part, True):
                validate(rel, True)
    elif cmd == "final":
        for part in PARTS + ["setup", "repro"]:
            old = (ROOT / f"exports/{part}.sha256").read_text()
            for line in old.splitlines():
                sha, rel = line.split("  ")
                if digest(AGRI / "outputs" / rel) != sha:
                    raise ValueError(f"changed result {rel}")
        package(cmd)
    else:
        package(cmd)
