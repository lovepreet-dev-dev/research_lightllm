import json

import pytest

from agrivlm.data import (
    category_counts, category_from_image, iter_conversation_pairs,
    load_vqa_bench, split_by_categories,
)


@pytest.mark.parametrize("name,expected", [
    ("alfalfa_odontothrips_loti_10.jpg", "alfalfa_odontothrips_loti"),
    ("apple_alternaria_leaf_spot_128.jpg", "apple_alternaria_leaf_spot"),
    ("image1.jpg", "image1"),
])
def test_category_from_image(name, expected):
    assert category_from_image(name) == expected


def test_load_vqa_bench_joins_and_validates(tmp_path):
    q = tmp_path / "q.jsonl"
    a = tmp_path / "a.json"
    q.write_text(
        '{"question_id": 0, "image": "apple_alternaria_leaf_spot_128.jpg", "question": "Are the spots brown?"}\n'
        '{"question_id": 1, "image": "apple_alternaria_leaf_spot_128.jpg", "question": "What is the cause?"}\n')
    a.write_text(json.dumps([
        {"question_id": 0, "image": "apple_alternaria_leaf_spot_128.jpg", "answer": "Yes", "answer_type": "CLOSED"},
        {"question_id": 1, "image": "apple_alternaria_leaf_spot_128.jpg", "answer": "Fungus", "answer_type": "OPEN"},
    ]))
    rows = load_vqa_bench(q, a)
    assert [r["category"] for r in rows] == ["apple_alternaria_leaf_spot"] * 2
    assert rows[1]["question"] == "What is the cause?" and rows[1]["answer_type"] == "OPEN"
    a.write_text(json.dumps([{"question_id": 9, "image": "x_1.jpg", "answer": "Yes", "answer_type": "CLOSED"}]))
    with pytest.raises(KeyError):
        load_vqa_bench(q, a)


def test_iter_conversation_pairs_multiturn_and_image_token():
    sample = {"image": "image1.jpg", "conversations": [
        {"from": "human", "value": "What color changes appear?\n<image>"},
        {"from": "gpt", "value": "Gray white to light yellow."},
        {"from": "human", "value": "How to prevent it?"},
        {"from": "gpt", "value": "Avoid direct sunlight exposure."},
    ]}
    pairs = list(iter_conversation_pairs([sample]))
    assert [p["turn"] for p in pairs] == [0, 1]
    assert pairs[0]["question"] == "What color changes appear?"
    bad = {"image": "x.jpg", "conversations": [{"from": "gpt", "value": "a"}, {"from": "human", "value": "b"}]}
    with pytest.raises(ValueError):
        list(iter_conversation_pairs([bad]))


def test_split_by_categories():
    items = [{"category": "a"}, {"category": "b"}, {"category": "a"}]
    seen, unseen = split_by_categories(items, {"b"})
    assert len(seen) == 2 and len(unseen) == 1
    assert category_counts(items)["a"] == 2


def test_vqa_image_subset_is_nested_and_deterministic():
    from agrivlm.data.agri_llava import vqa_image_subset
    imgs = [f"cat_{i}.jpg" for i in range(100)]
    s10, s25, s50 = (vqa_image_subset(imgs, f) for f in (0.1, 0.25, 0.5))
    assert len(s10) == 10 and len(s25) == 25 and len(s50) == 50
    assert s10 <= s25 <= s50
    assert vqa_image_subset(reversed(imgs), 0.25) == s25


def test_val_split_disjoint_from_training(tmp_path):
    import json as _j
    from agrivlm.data import build_train_pairs, load_val_rows, val_images
    conv = [{"image": f"cat{i % 7}_{i}.jpg", "conversations": [{"from": "human", "value": "Q?"},
                                                              {"from": "gpt", "value": "Yes" if i % 2 else "aphid"}]}
            for i in range(40)]
    (tmp_path / "vqa").mkdir()
    (tmp_path / "vqa" / "agri_llava_vqa_train.json").write_text(_j.dumps(conv))
    val = val_images(tmp_path)
    assert len(val) == 6
    train_imgs = {p["image"] for p in build_train_pairs(tmp_path, ["vqa"], exclude_val=True)}
    assert not (train_imgs & val) and len(train_imgs) == 34
    rows = load_val_rows(tmp_path)
    assert {r["image"] for r in rows} == val and {r["answer_type"] for r in rows} <= {"OPEN", "CLOSED"}
