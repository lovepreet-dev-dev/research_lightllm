"""Unit tests of the new experiment code: pure functions and small synthetic data only."""
import json
import random

import numpy as np
import pytest

import analyze
import analyze_readout
import build_contexts as bc
import common
import plantwild as pw
import readout
import train_ext
import verify_rebuild

cand = common.candidates_module()


def unit(rows):
    x = np.asarray(rows, np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture()
def memory():
    """Six library photos of three categories and one query photo; every photo has one identification turn."""
    cats = ["apple_scab", "apple_scab", "corn_rust", "corn_rust", "rice_blast", "rice_blast"]
    names = [f"{c}_{i}.jpg" for i, c in enumerate(cats)]
    turns = [{"uid": f"t{i}", "image": n, "image_path": f"/x/{n}", "category": c, "question": cand.CANON_Q,
              "answer": c.replace("_", " ")} for i, (n, c) in enumerate(zip(names, cats))]
    vectors = unit([[1, 0, 0], [0.9, 0.3, 0], [0, 1, 0], [0.1, 1, 0.2], [0, 0, 1], [0.3, 0, 1], [1, 0.2, 0.1]])
    paths = [t["image_path"] for t in turns] + ["/x/apple_scab_99.jpg"]
    image = dict(zip(paths, vectors))
    clip = dict(zip(paths, np.eye(7, dtype=np.float32)))              # no near-duplicates
    text = {cand.CANON_Q: np.array([1.0, 0.0], np.float32)}
    return cand.Memory(turns, [paths[-1]], image, clip, text), turns


# ---------------------------------------------------------------- statistics
def test_cluster_interval_counts_clusters_not_rows():
    values = [0.0, 100.0]
    few = common.cluster_interval(values * 50, ["a", "b"] * 50, draws=2000)
    assert few == [0.0, 100.0]                                        # two photos stay two photos, however often repeated
    many = common.cluster_interval(values * 50, list(range(100)), draws=2000)
    assert 35 < many[0] < 50 < many[1] < 65


def test_summary_counts_losses_and_repairs():
    rows = [{"image": str(i), "category": "c", "before": a, "after": b} for i, (a, b) in enumerate([(1, 0), (1, 1), (0, 1), (1, 0)])]
    s = common.summary(rows)
    assert (s["prior_correct"], s["lost"], s["repaired"], s["delta"]) == (3, 2, 1, -25.0)


def test_pair_rows_refuses_unmatched_cases():
    row = {"fold": 0, "seed": 0, "image": "a", "category": "c", "question": -1, "metric": "naming", "score": 1.0}
    assert common.pair_rows([row], [{**row, "score": 0.0}])[0]["after"] == 0.0
    with pytest.raises(ValueError):
        common.pair_rows([row], [{**row, "image": "b"}])


def test_change_difference_sign():
    base = {"fold": 0, "seed": 0, "category": "c", "question": -1, "metric": "naming"}
    ref = [{**base, "image": str(i), "before": 1.0, "after": 0.0} for i in range(4)]
    alt = [{**base, "image": str(i), "before": 1.0, "after": 1.0} for i in range(4)]
    assert analyze.change_difference(ref, alt)["delta"] == 100.0       # the alternative loses less


# ---------------------------------------------------------------- contexts
def test_names_only_keeps_list_and_drops_cases(memory):
    m, turns = memory
    rec = m.candx("/x/apple_scab_99.jpg", cand.CANON_Q, m.mask(None))
    own = cand.own_lines(rec, "apple_scab")
    out = bc.names_only({**cand.public(rec), "cct_lines": own, "own_in_candidates": True}, cand.CASES_HEAD, cand.TAIL)
    lines = out["context"].split("\n")
    assert lines[0] == cand.HEAD and lines[-1] == cand.TAIL and len(lines) == 2 + len(rec["candidates"])
    assert cand.CASES_HEAD not in lines and "Q:" not in out["context"]
    assert out["cct_lines"] and all("apple scab" in lines[i] for i in out["cct_lines"])
    assert len(own) > len(out["cct_lines"])                            # the renamed case lines are gone


def test_sub_library_keeps_own_category_and_varies():
    cats, rng = {f"c{i}" for i in range(80)}, random.Random(0)
    libs = [bc.sub_library(cats, "c3", rng) for _ in range(200)]
    assert all("c3" in lib and lib <= cats for lib in libs)
    sizes = [len(lib) for lib in libs]
    assert min(sizes) >= round(bc.KEEP_MIN * 79) and max(sizes) <= 80 and len(set(sizes)) > 20


def test_variable_rows_reproducible_and_marked(memory):
    m, turns = memory
    known = {"apple_scab", "corn_rust", "rice_blast"}
    a, b = (bc.variable_rows(cand, m, turns, known, "t") for _ in range(2))
    assert a == b and all(len(r["alts"]) == bc.N_LIB for r in a)
    for row, turn in zip(a, turns):
        for alt in row["alts"]:
            shown = [c["category"] for c in alt["candidates"]]
            assert alt["own_in_candidates"] == (turn["category"] in shown)
            assert bool(alt["cct_lines"]) == alt["own_in_candidates"]


def test_replay_has_all_new_and_as_many_old():
    new, old = [f"n{i}" for i in range(10)], [f"o{i}" for i in range(50)]
    r = bc.replay_uids(new, old, 1)
    assert set(new) <= set(r) and len(r) == len(set(r)) == 20
    assert r == bc.replay_uids(new[::-1], old[::-1], 1) != bc.replay_uids(new, old, 2)


def test_verify_compares_only_memory_candidates():
    old = [{"category": "a", "name": "A", "source": "memory"}, {"category": "b", "name": "B", "source": "memory"},
           {"category": None, "name": "x", "source": "greedy"}]
    new = [{"category": "a", "name": "A"}, {"category": "b", "name": "B"}]
    assert verify_rebuild.compare(old, new) == (True, True, True)
    assert verify_rebuild.compare(old, new[::-1]) == (False, False, False)


# ---------------------------------------------------------------- training wrapper
def alternative(memory):
    m, turns = memory
    rec = m.candx(turns[0]["image_path"], turns[0]["question"], m.mask(None))
    return {**cand.public(rec), "own_in_candidates": True, "cct_lines": cand.own_lines(rec, "apple_scab")}, turns[0]


def test_turn_with_context_renames_question_answer_and_list(memory):
    alt, turn = alternative(memory)
    item = {**turn, "q0": turn["question"]}
    plain = train_ext.turn_with_context(item, alt, ["apple scab"], 0.0, random.Random(0))
    assert plain["question"] == alt["context"] + "\n" + turn["question"] and plain["answer"] == "apple scab"
    new = train_ext.turn_with_context(item, alt, ["apple scab"], 1.0, random.Random(0))
    assert new["answer"] != "apple scab" and new["answer"] in new["question"]
    assert "apple scab" not in new["question"].lower() and "corn rust" in new["question"]
    missing = train_ext.turn_with_context(item, {**alt, "own_in_candidates": False}, ["apple scab"], 1.0, random.Random(0))
    assert missing["answer"] == "apple scab"                           # not in the list: never renamed


def test_select_pairs_keeps_original_question(tmp_path):
    pairs = [{"uid": u, "question": f"q{u}"} for u in "abc"]
    file = tmp_path / "u.json"
    file.write_text(json.dumps(["c", "a"]))
    out = train_ext.select_pairs(pairs, str(file))
    assert [p["uid"] for p in out] == ["a", "c"] and out[0]["q0"] == "qa" and out[0]["history"] == []
    file.write_text(json.dumps(["z"]))
    with pytest.raises(SystemExit):
        train_ext.select_pairs(pairs, str(file))


def test_variable_pairs_needs_contexts_for_every_turn():
    pairs = [{"uid": "a", "question": "q", "q0": "q", "answer": "x", "category": "apple_scab", "image_path": "p"}]
    with pytest.raises(SystemExit):
        train_ext.VariablePairs(pairs, 0.5, {})


# ---------------------------------------------------------------- PlantWild
def test_plantwild_labels_and_questions():
    assert pw.slug("Bell pepper leaf-spot") == "bell_pepper_leaf_spot"
    assert pw.is_healthy("apple leaf", "apple") and not pw.is_healthy("cherry leaf spot", "cherry")
    assert pw.answer_of("apple leaf", "apple") == "healthy apple leaf" and pw.answer_of("corn smut", "corn") == "corn smut"
    assert pw.QUESTIONS[0] == cand.CANON_Q
    assert all(cand.id_short_answer(q, "corn smut") == "corn smut" for q in pw.QUESTIONS)


def test_plantwild_choice_is_disjoint_and_stable():
    files = [f"{i}.jpg" for i in range(27)]
    library, queries = pw.choose(files, "x")
    assert (len(library), len(queries)) == (18, 9) and not set(library) & set(queries)
    assert pw.choose(files[::-1], "x") == (library, queries)
    big = pw.choose([f"{i}.jpg" for i in range(300)], "x")
    assert (len(big[0]), len(big[1])) == (pw.N_LIBRARY, pw.N_QUERY)


# ---------------------------------------------------------------- readout
def test_rotation_round_trip():
    options = list("wxyz")
    for shift in range(4):
        shown = readout.rotate(options, shift)
        assert all(options[readout.unrotate(p, shift)] == shown[p] for p in range(4))
        # the mapping used when probabilities are stored in the original option order
        assert [shown[(j - shift) % 4] for j in range(4)] == options


def test_donors_come_from_other_inquiries():
    rows = [{"question_id": i, "faq_id": i // 2, "qtype": "ab"[i % 2], "images": [f"{i // 2}_{j}" for j in range(1 + (i // 2) % 2)]}
            for i in range(16)]
    d, byid = readout.donors(rows), {r["question_id"]: r for r in rows}
    for r in rows:
        other = byid[d[r["question_id"]]]
        assert other["faq_id"] != r["faq_id"] and len(other["images"]) == len(r["images"]) and other["qtype"] == r["qtype"]
    assert d == readout.donors(rows)


def test_readout_outcomes_use_the_right_answer():
    right = [0.1, 0.7, 0.1, 0.1]
    wrong = [0.7, 0.1, 0.1, 0.1]
    row = {"gold": 1, "letter": {i: [right, right, wrong, wrong] for i in analyze_readout.IMAGES},
           "text": {i: [-2.0, -1.0, -3.0, -3.0] for i in analyze_readout.IMAGES}, "prior": [-3.0, -1.0, -3.0, -3.0]}
    out = analyze_readout.outcomes({7: row})
    assert out["letter", "aligned"][0] == 0.5 and out["letter_original_order", "none"][0] == 1.0
    assert out["text", "aligned"][0] == 1.0 and out["text_minus_prior", "aligned"][0] == 0.0
