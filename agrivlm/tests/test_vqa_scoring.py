import json

import pytest

from agrivlm.eval.agri_vqa import load_answers, load_predictions, score_official, score_strict
from agrivlm.third_party.agri_llava_eval.evaluate_metrics import calculate_f1score
from agrivlm.third_party.agri_llava_eval.glossary import normalize_word

GT = [
    {"question_id": 0, "image": "alfalfa_odontothrips_loti_10.jpg", "answer": "Odontothrips loti", "answer_type": "OPEN"},
    {"question_id": 1, "image": "alfalfa_odontothrips_loti_10.jpg", "answer": "No", "answer_type": "CLOSED"},
    {"question_id": 2, "image": "alfalfa_odontothrips_loti_10.jpg", "answer": "Yes", "answer_type": "CLOSED"},
    {"question_id": 3, "image": "alfalfa_odontothrips_loti_10.jpg", "answer": "6.3-12.2 days", "answer_type": "OPEN"},
]
PRED = [
    {"question_id": 0, "answer": "The insect is Odontothrips loti."},
    {"question_id": 1, "answer": "Yes, but not sure."},      # wrong — but contains "not"
    {"question_id": 2, "answer": "Yes."},
    {"question_id": 3, "answer": "about 7 days"},
]


def test_open_f1_known_value():
    _, items = score_official(GT, PRED)
    # "the" is dropped as an article: pred = insect is odontothrips loti -> P=2/4, R=2/2
    assert items[0]["f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)


def test_official_closed_substring_quirk_is_reproduced_and_strict_fixes_it():
    _, official = score_official(GT, PRED)
    _, strict = score_strict(GT, PRED)
    assert official[1]["hit"] == 1   # "no" is a substring of "not"
    assert strict[1]["hit"] == 0
    assert official[2]["hit"] == strict[2]["hit"] == 1


def test_open_scores_match_vendored_function_exactly():
    _, items = score_official(GT, PRED)
    for g, p, it in zip(GT, PRED, items):
        if g["answer_type"] != "OPEN":
            continue
        expected = calculate_f1score(normalize_word(p["answer"].lower()), normalize_word(g["answer"].lower()))[0]
        assert it["f1"] == pytest.approx(expected)


def test_summary_is_percent_and_counts_types():
    summary, _ = score_official(GT, PRED)
    assert summary["n_open"] == 2 and summary["n_closed"] == 2
    assert summary["closed_accuracy"] == pytest.approx(100.0)


def test_misaligned_predictions_raise():
    with pytest.raises(ValueError):
        score_official(GT, list(reversed(PRED)))


def test_loaders_roundtrip(tmp_path):
    a, p = tmp_path / "answers.json", tmp_path / "pred.jsonl"
    a.write_text(json.dumps(GT))
    p.write_text("\n".join(json.dumps(x) for x in PRED) + "\n")
    assert load_answers(a) == GT and load_predictions(p) == PRED
