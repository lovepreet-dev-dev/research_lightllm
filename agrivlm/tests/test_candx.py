"""Plan 14 (CanDx): candidate ranking, context line indices, renaming, near-duplicate exclusion, photo1 memory."""
import importlib.util
import random
from pathlib import Path

import numpy as np

from agrivlm.cct import candx_names, cct_prompt, pseudo_name

_DIR = Path(__file__).resolve().parents[1] / "future" / "14_candx"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"candx_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cand = _load("candidates")
infer = _load("infer_items")


def _unit(rows):
    x = np.asarray(rows, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_folds_partition_and_determinism():
    cats = [f"crop_cat{i}" for i in range(102)]
    f1, f2 = cand.make_folds(cats), cand.make_folds(list(reversed(cats)))
    assert f1 == f2 and len(f1) == 5
    assert sorted(c for f in f1 for c in f) == sorted(cats)
    assert sorted(len(f) for f in f1) == [20, 20, 20, 21, 21]
    assert cand.make_folds(cats, seed=1) != f1


def test_rank_photos_excludes_query_and_near_duplicates():
    S = np.array([[1.0, 0.9, 0.8, 0.7], [0.9, 1, 0, 0], [0.8, 0, 1, 0], [0.7, 0, 0, 1]])
    ND = np.eye(4, dtype=bool)
    ND[0, 1] = ND[1, 0] = True                     # photo 1 is a near-duplicate of the query 0
    mask = np.array([True, True, True, True])
    r = cand.rank_photos(0, mask, S, ND)
    assert [j for j, _ in r] == [2, 3]
    mask[2] = False                                 # not in the memory
    assert [j for j, _ in cand.rank_photos(0, mask, S, ND)] == [3]


def test_rank_categories_by_best_photo():
    ranked = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (4, 0.5)]
    cat_of = ["a", "a", "b", "c", "b"]
    assert cand.rank_categories(ranked, cat_of, k=5) == [("a", 0.9), ("b", 0.7), ("c", 0.6)]
    assert cand.rank_categories(ranked, cat_of, k=2) == [("a", 0.9), ("b", 0.7)]


def test_candx_context_format_and_line_indices():
    cands = [{"category": f"c{i}", "name": f"Name {i}", "sim": 0.7 - i / 100} for i in range(5)]
    cases = [{"question": "What is it?", "answer": " ".join(["w"] * 40)}, {"question": "Q2", "answer": "short"},
             {"question": "Q3", "answer": "x"}]
    ctx, cl, kl = cand.candx_context(cands, cases)
    lines = ctx.split("\n")
    assert lines[0] == cand.HEAD and lines[6] == "Reference cases:" and lines[-1] == cand.TAIL
    assert cl == [1, 2, 3, 4, 5] and kl == [7, 8, 9] and len(lines) == 11
    assert lines[1] == "1. Name 0 (similarity 0.70)"
    assert lines[7].endswith(" ...") and len(lines[7].split(" A: ")[1].split()) == 31   # 30 words + "..."
    assert lines[8] == "2. Q: Q2 A: short"


def test_own_lines_and_renaming():
    cands = [{"category": "apple_scab", "name": "Apple scab", "sim": 0.8},
             {"category": "pear_rust", "name": "Pear rust disease", "sim": 0.7}]
    cases = [{"question": "What disease is this?", "answer": "Apple scab"},
             {"question": "What disease is this?", "answer": "Pear rust disease"}]
    ctx, cl, kl = cand.candx_context(cands, cases)
    rec = {"candidates": cands, "_cand_lines": cl, "_case_lines": kl,
           "retrieved": [{"category": "apple_scab"}, {"category": "pear_rust"}]}
    lines = cand.own_lines(rec, "apple_scab")
    assert lines == [1, 4]
    names = candx_names(["apple scab leaves"], cands, "apple_scab")
    assert names == ["apple scab leaves", "Apple scab"]
    new = pseudo_name(random.Random(0))
    prompt, ans = cct_prompt("Is this Apple scab?", "Yes, apple scab.", ctx, lines, names, new)
    pl = prompt.split("\n")
    assert pl[1] == f"1. {new} (similarity 0.80)" and pl[4].endswith(f"A: {new}")
    assert "Pear rust disease" in pl[2] and "Pear rust disease" in pl[5]          # other categories untouched
    assert pl[-1] == f"Is this {new}?" and ans == f"Yes, {new}."
    # training prompt (context + newline + question) equals the inference prompt
    row = infer.with_context([{"item_id": "x", "question": "Q?"}], None, "item_id")
    assert row[0]["question"] == "Q?"
    assert cct_prompt("Q?", "A", ctx, [], names, new)[0] == f"{ctx}\nQ?"


def test_photo1_choice():
    by_cat = {"c": ["c_1.jpg", "c_2.jpg", "c_3.jpg"]}
    dup = {("c_3.jpg", "c_1.jpg")}
    is_dup = lambda a, b: (a, b) in dup or (b, a) in dup   # noqa: E731
    assert cand.photo1_choice("c_9.jpg", "c", by_cat, is_dup) == "c_1.jpg"
    assert cand.photo1_choice("c_1.jpg", "c", by_cat, is_dup) == "c_2.jpg"      # not itself
    assert cand.photo1_choice("c_3.jpg", "c", by_cat, is_dup) == "c_2.jpg"      # not its near-duplicate
    assert cand.photo1_choice("d_1.jpg", "d", by_cat, is_dup) is None


def test_memory_candidates_near_duplicates_and_leave_one_out_names():
    root = "/x/vqa/images/"
    imgs = ["apple_scab_1.jpg", "apple_scab_2.jpg", "pear_rust_1.jpg", "corn_smut_1.jpg"]
    paths = [root + i for i in imgs]
    I = dict(zip(paths, _unit([[1, 0, 0], [0.9, 0.1, 0], [0.8, 0.3, 0], [0, 0, 1]])))
    C = dict(zip(paths, _unit([[1, 0, 0], [0, 1, 0], [0.999, 0.02, 0], [0, 0, 1]])))   # pear_rust_1 ~ dup of apple_scab_1
    q = "What is the name of the disease in the picture?"
    turns = [{"uid": f"vqa:{k}:0", "image": im, "image_path": p, "category": im.rsplit("_", 1)[0], "question": q,
              "answer": ans} for k, (im, p, ans) in enumerate(zip(imgs, paths, ["Scab A", "Scab B", "Rust", "Smut"]))]
    T = {q: np.array([1.0, 0.0], dtype=np.float32), cand.CANON_Q: np.array([1.0, 0.0], dtype=np.float32)}
    M = cand.Memory(turns, [], I, C, T)
    rec = M.candx(paths[0], cand.CANON_Q, M.mask(None))
    assert [h["image"] for h in rec["retrieved"]] == ["apple_scab_2.jpg", "corn_smut_1.jpg"]   # own + dup removed
    assert [c["category"] for c in rec["candidates"]] == ["apple_scab", "corn_smut"]
    assert rec["candidates"][0]["name"] == "Scab B"          # the query's own answer is not used for the name
    rec2 = M.candx(paths[3], cand.CANON_Q, M.mask({"apple_scab", "corn_smut"}))
    assert "pear_rust" not in [c["category"] for c in rec2["candidates"]]
    assert rec2["candidates"][0]["category"] == "apple_scab"


def test_build_pool_dedupes_greedy_answer():
    cands = [{"category": "apple_scab", "name": "Apple scab"}, {"category": "pear_rust", "name": "Pear rust"}]
    assert [p["source"] for p in infer.build_pool(cands, "apple scab")] == ["memory", "memory"]
    pool = infer.build_pool(cands, "Corn smut")
    assert pool[-1] == {"name": "Corn smut", "source": "greedy", "category": None}
    assert len(infer.build_pool(cands, "  ")) == 2
