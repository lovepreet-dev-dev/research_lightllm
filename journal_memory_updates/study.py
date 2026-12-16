"""Fixed-schedule study. The default pilot only scores unused training groups."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from router import compare, simulate, threshold, upper_bound


def assignment(classes, names, hosts, dataset, rng):
    by_host = defaultdict(list)
    healthy = set()
    for c in classes:
        if names[c] in ("normal", hosts[c] + " leaf"):
            healthy.add(hosts[c])
        else:
            by_host[hosts[c]].append(c)
    n_new = 4 if dataset == "paddy" else sum(map(len, by_host.values()))//2
    candidates = {}
    for host, labels in sorted(by_host.items()):
        candidates[host] = rng.permutation(labels).tolist()
        if host not in healthy:
            candidates[host].pop()
    new = []
    while any(candidates.values()) and len(new) < n_new:
        for host in rng.permutation(sorted(candidates)):
            if candidates[host] and len(new) < n_new:
                new.append(candidates[host].pop())
    old = sorted(set(classes) - set(new))
    if len(new) < 4 or len(old) < 2:
        raise ValueError("Insufficient eligible categories")
    return old, new


def design(rows, dataset, seed, shots, pilot):
    names = np.array(sorted({r["label"] for r in rows}))
    host_map = {r["label"]:r["host"] for r in rows}
    hosts = np.array([host_map[n] for n in names])
    y = np.searchsorted(names, [r["label"] for r in rows])
    splits = defaultdict(lambda:defaultdict(list))
    for i, r in enumerate(rows):
        if r.get("keep"):
            splits[int(y[i])][r["split"]].append(i)
    valid = [c for c in sorted(splits) if len(splits[c]["train"]) >= 30 and
             len(splits[c]["val"]) >= 3 and len(splits[c]["test"]) >= 5]
    streams = np.random.SeedSequence(seed).spawn(4)
    chooser, sampler, order, sim = [np.random.default_rng(s) for s in streams]
    old, new = assignment(valid, names, hosts, dataset, chooser)
    order.shuffle(new)
    pool, additions, cal, test = {}, {}, [], []
    for c in valid:
        train = sampler.permutation(sorted(splits[c]["train"]))
        if c in old:
            pool[c] = train[:30]
            extra = train[30:]
        else:
            additions[c] = train[:shots]
            extra = train[10:]
        if pilot:
            # Disjoint proxy validation and evaluation, capped for class imbalance.
            if c in old:
                cal.extend(extra[:len(extra)//2][:250])
                test.extend(extra[len(extra)//2:][:250])
            else:
                test.extend(extra[:250])
        else:
            if c in old:
                cal.extend(splits[c]["val"])
            test.extend(splits[c]["test"])
    indices = [*cal, *test, *np.concatenate(list(pool.values())), *np.concatenate(list(additions.values()))]
    if len(set(rows[i]["group"] for i in indices)) != len(indices):
        raise ValueError("Group overlap")
    if pilot and any(rows[i]["split"] != "train" for i in indices):
        raise ValueError("Pilot accessed a reserved group")
    return names, hosts, y, pool, new, additions, np.array(cal), np.array(test), sim


def benefit_ci(y, difference):
    """Two-stage paired cluster bootstrap over new categories and independent image groups."""
    rng = np.random.default_rng(20261216)
    samples = np.zeros((10000, len(np.unique(y))))
    for col, c in enumerate(np.unique(y)):
        delta = difference[y == c]
        for start in range(0, len(samples), 500):
            samples[start:start+500, col] = rng.choice(delta, (500, len(delta))).mean(1)
    # Independent image draws for repeated selections of the same class.
    cats = rng.integers(samples.shape[1], size=samples.shape)
    reps = rng.integers(len(samples), size=samples.shape)
    boot = samples[reps, cats].mean(axis=1)
    return np.round(100*np.percentile(boot, [2.5, 97.5]), 3).tolist()


def precision(labels, delta):
    # Sensitivity for a two-sided, paired class-level comparison. No pooling across schedules.
    class_delta = np.array([delta[labels == c].mean() for c in np.unique(labels)])
    se = float(class_delta.std(ddof=1) / np.sqrt(len(class_delta)))
    result = dict(classes=len(class_delta), disagreement_pct=float(100*np.mean(delta != 0)))
    if se == 0:
        return dict(result, status="No estimated between-class variance")
    normal = NormalDist()
    z = normal.inv_cdf(.975)
    return dict(result, se_points=100*se, mde80_points=100*(z+normal.inv_cdf(.8))*se,
                power_3pt=1-normal.cdf(z-.03/se)+normal.cdf(-z-.03/se))


def verify_freeze(path, dataset, encoder, seed, shots, records_hash, features_hash):
    if encoder not in ("dino", "clip") or not path.is_file():
        raise ValueError("External scoring requires reviewed v1.0 and a planned encoder")
    spec = json.loads(path.read_text())
    key = dataset + "_" + encoder
    if (spec.get("version") != "1.0" or spec.get("duplicate_review") != "complete" or
            not spec.get("code_commit") or seed not in spec["seeds"] or shots not in spec["shots"] or
            spec["records"][dataset] != records_hash or spec["features"][key] != features_hash):
        raise ValueError("Unreviewed or mismatched release manifest")
    for name in ("study.py", "router.py", "prepare.py", "embed.py", "PROTOCOL.md"):
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != spec["files"][name]:
            raise ValueError("Frozen file mismatch " + name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(base, expanded, scores, truth, cal_count, new_mask, alpha):
    correct = base == truth
    calibration = (np.arange(len(truth)) < cal_count) & correct
    old = (np.arange(len(truth)) >= cal_count) & ~new_mask & correct
    wrong = expanded != truth[:, None]
    n = int(old.sum())
    if not n or not new_mask.any():
        raise ValueError("No eligible test cases")
    decisions, output = {}, {}
    for method, values in scores.items():
        cutoff = threshold(values[calibration], wrong[calibration], alpha)
        decisions[method] = values > cutoff
        output[method] = {"threshold":float(cutoff) if np.isfinite(cutoff) else str(cutoff)}
    decisions["expanded"] = np.ones_like(wrong, bool)
    decisions["original"] = np.zeros_like(wrong, bool)
    labels = truth[new_mask]
    new_hits = {}
    for method, use in decisions.items():
        harms = (use & wrong)[old]
        failures = int(harms.any(axis=1).sum())
        hit = np.where(use[:, -1], expanded[:, -1], base) == truth
        new_hits[method] = hit[new_mask].astype(float)
        by_class = {str(c):round(100*new_hits[method][labels == c].mean(), 4) for c in np.unique(labels)}
        output.setdefault(method, {}).update(old_correct=n, harmed=failures, risk=round(100*failures/n, 4),
            upper95=round(100*upper_bound(failures, n), 4),
            cumulative_harm=np.maximum.accumulate(harms, axis=1).sum(0).tolist(),
            new_macro=round(float(np.mean(list(by_class.values()))), 4), new_class_accuracy=by_class)
    summary = dict(calibration_correct=int(calibration.sum()), new_count=len(labels), methods=output)
    if "local" in new_hits:
        delta = new_hits["local"] - new_hits["margin"]
        summary["local_minus_margin_ci"] = benefit_ci(labels, delta)
        summary["sensitivity"] = precision(labels, delta)
        summary["local_minus_global_ci"] = benefit_ci(labels, new_hits["local"] - new_hits["global"])
    return summary, decisions


def run(dataset, encoder, seed, shots, pilot):
    directory = Path("private") / dataset
    raw = (directory / "records.json").read_bytes()
    rows = json.loads(raw)
    features = np.load(directory / (encoder + ".npy"), allow_pickle=False)
    if len(features) != len(rows) or not np.isfinite(features).all():
        raise ValueError("Invalid feature matrix")
    records_hash = hashlib.sha256(raw).hexdigest()
    features_hash = hashlib.sha256(features.tobytes()).hexdigest()
    frozen = None if pilot else verify_freeze(Path("freeze_v1.json"), dataset, encoder, seed, shots,
                                               records_hash, features_hash)
    names, hosts, labels, pool, new, support, cal, test, rng = design(rows, dataset, seed, shots, pilot)
    used = np.concatenate([cal, test, *pool.values(), *support.values()])
    if not np.allclose(np.linalg.norm(features[used], axis=1), 1, atol=1e-4):
        raise ValueError("Missing or unnormalized embeddings")
    learners, counts = simulate(features, hosts, pool, labels, rng)
    base = {c:ids[:20] for c, ids in pool.items()}
    reference = np.concatenate([ids[20:] for ids in pool.values()])
    queries = np.concatenate([cal, test])
    expanded, scores, current = [], defaultdict(list), {}
    for t in range(4):
        current.update({c:support[c] for c in new[t::4]})
        original, predicted, x = compare(features, hosts, base, current, reference, labels[reference], queries)
        expanded.append(predicted)
        scores["margin"].append(x[:, 0])
        scores["rank"].append(x[:, 6])
        for name, model in learners.items():
            scores[name].append(model.score(x))
    scores = {key:np.column_stack(v) for key,v in scores.items()}
    expanded = np.column_stack(expanded)
    manifest = dict(dataset=dataset, seed=seed, shots=shots, encoder=encoder, pilot=pilot, classes=names.tolist(),
                    training_counts=counts, release_order=new, calibration=len(cal), evaluation=len(test),
                    records_sha256=records_hash, features_sha256=features_hash, freeze_sha256=frozen,
                    study_sha256=hashlib.sha256(Path("study.py").read_bytes()).hexdigest(),
                    router_sha256=hashlib.sha256(Path("router.py").read_bytes()).hexdigest())
    record = {"ids":queries, "base":original, "expanded":expanded, "truth":labels[queries], **scores}
    for alpha in (.01, .02, .05):
        result, decisions = evaluate(original, expanded, scores, labels[queries], len(cal),
                                     np.isin(labels[queries], new), alpha)
        manifest[str(alpha)] = result
        if alpha == .02:
            for method, use in decisions.items():
                record["switch_"+method] = use
            print(dataset, seed, counts, result["calibration_correct"],
                  {k:(v["risk"],v["new_macro"]) for k,v in result["methods"].items()})
    tag = "pilot" if pilot else "external"
    target = Path("results") / f"{tag}_{dataset}_{encoder}_{shots}_{seed}.json"
    tmp = target.with_suffix(".tmp")
    np.savez_compressed(directory / (target.stem + ".npz"), **record)
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="colour", choices=["colour", "student", "dino", "clip"])
    parser.add_argument("--dataset", choices=["plantwild", "paddy"], required=True)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--shots", type=int, choices=[1, 5, 10], default=5)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    run(args.dataset, args.encoder, args.seed, args.shots, not args.external)
