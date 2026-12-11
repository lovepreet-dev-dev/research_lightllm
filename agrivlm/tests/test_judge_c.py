"""Plan 14, Addendum C3: judge references, file discovery and the judged-endpoint statistics."""
import importlib.util
import json
from pathlib import Path

_DIR = Path(__file__).resolve().parents[1] / "future" / "14_candx"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"candx_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


judge = _load("judge_c")
ja = _load("judge_analysis")


def test_reference_name_canonical_first_and_dedup():
    gold = {"rice_blast": ["Rice blast", "rice blast", "Magnaporthe oryzae"]}
    canon = {"rice_blast": "Rice blast"}
    assert judge.reference_name("rice_blast", gold, canon) == "Rice blast (also called: Magnaporthe oryzae)"
    assert judge.reference_name("leaf_miner", {}, {}) == "leaf miner"
    assert judge.reference_name("x", {"x": ["Only"]}, {}) == "Only"


def test_discover_endpoint_files(tmp_path):
    root = tmp_path / "outputs/f14"
    for rel in ("fold0/candx_s0_items_full_candx.jsonl", "fold0/candx_s1_vqa_full_candx.jsonl",
                "fold0/candx_s0_items_photo1_candx.jsonl", "full/sft_s2_vqa_none.jsonl", "fold3/sft_s0_items_full_raw.jsonl"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("{}\n")
    jobs = judge.discover({"f14": str(root)}, tmp_path / "j")
    got = {(k, str(d.relative_to(tmp_path / "j"))) for k, _, d in jobs}
    assert got == {("items", "f14/fold0/candx_s0_items_full_candx.judge.jsonl"),
                   ("vqa", "f14/fold0/candx_s1_vqa_full_candx.judge.jsonl"),
                   ("vqa", "f14/full/sft_s2_vqa_none.judge.jsonl"),
                   ("items", "f14/fold3/sft_s0_items_full_raw.judge.jsonl")}   # photo1 is not an endpoint file


def test_seed_mean_and_paired(tmp_path):
    def w(name, probs):
        p = tmp_path / name
        p.write_text("".join(json.dumps({"id": i, "p_correct": v}) + "\n" for i, v in probs.items()))
        return p
    a = [w("a0", {"x": 0.9, "y": 0.2, "z": 0.7}), w("a1", {"x": 0.8, "y": 0.6})]   # z missing in seed 1
    m = ja.seed_mean(a)
    assert m == {"x": 1.0, "y": 0.5}
    t = ja.paired(m, {"x": 0.0, "y": 0.5, "q": 1.0})
    assert t["n"] == 2 and abs(t["diff"] - 50.0) < 1e-9 and 0 <= t["p"] <= 1
    assert ja.kappa(__import__("numpy").array([1, 0, 1, 0.]), __import__("numpy").array([1, 0, 1, 0.])) == 1.0
