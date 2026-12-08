import random
import re

from agrivlm.cct import (ID_RE, category_names, cct_prompt, eligible, mentions, pseudo_name, substitute)

CTX = ("Reference cases from the training data with similar images (use them only if they are relevant):\n"
       "1. Q: What may be the cause of the spots in the picture? A: Apple Alternaria Leaf Spot\n"
       "2. Q: What is the name of the insect in the picture? A: Odontothrips loti\n"
       "Now answer the question about the new image.")


def test_pseudo_name_shape_and_determinism():
    a, b = pseudo_name(random.Random(3)), pseudo_name(random.Random(3))
    assert a == b and re.fullmatch(r"[A-Z][a-z]+ [a-z]+", a)


def test_category_names():
    pairs = [{"category": "apple_alternaria_leaf_spot", "question": "What may be the cause of the spots?",
              "answer": "Apple Alternaria Leaf Spot"},
             {"category": "apple_alternaria_leaf_spot", "question": "Is it brown?", "answer": "Yes"},
             {"category": "alfalfa_odontothrips_loti", "question": "What is the name of the insect in the picture?",
              "answer": "Odontothrips loti."},
             {"category": "instruct", "question": "x", "answer": "y"}]
    n = category_names(pairs)
    assert set(n) == {"apple_alternaria_leaf_spot", "alfalfa_odontothrips_loti"}
    assert n["apple_alternaria_leaf_spot"][0].lower() == "apple alternaria leaf spot"
    assert "alternaria leaf spot" in n["apple_alternaria_leaf_spot"]
    assert "Odontothrips loti" in n["alfalfa_odontothrips_loti"]
    assert ID_RE.search("What is the name of the insect in the picture?")


def test_substitute_longest_first_and_whole_words():
    names = ["apple alternaria leaf spot", "alternaria leaf spot"]
    assert substitute("Is Apple Alternaria leaf spot common?", names, "Kalo vin") == "Is Kalo vin common?"
    assert substitute("alternaria leaf spots", names, "X") == "alternaria leaf spots"   # not a whole-word match
    assert mentions("about ALTERNARIA LEAF SPOT here", names) and not mentions("nothing", names)
    assert substitute("text", [], "X") == "text"


def test_cct_prompt_only_touches_same_category_lines():
    names = ["apple alternaria leaf spot"]
    q, a = "What is the dissemination method of Apple Alternaria leaf spot?", "Wind and rain"
    assert eligible(q, a, CTX, [1], names)
    assert not eligible(q, a, CTX, [2], names)       # the same-category line must mention the name
    assert not eligible("Is it brown?", "Yes", CTX, [1], names)
    prompt, ans = cct_prompt(q, a, CTX, [1], names, "Kalo vin")
    lines = prompt.split("\n")
    assert lines[1].endswith("A: Kalo vin") and "Odontothrips loti" in lines[2]
    assert lines[-1] == "What is the dissemination method of Kalo vin?" and ans == "Wind and rain"
    _, ans2 = cct_prompt("What may be the cause?", "Apple Alternaria Leaf Spot", CTX, [1], names, "Kalo vin")
    assert ans2 == "Kalo vin"
