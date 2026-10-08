import json

from PIL import Image

from agrivlm.data import prepare, read_jsonl


def _img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (120, 60, 30)).save(path)


def _raw(tmp_path):
    vqa, inst = tmp_path / "vqa", tmp_path / "inst"
    train = []
    for cat in ["apple_scab", "rice_blast"]:
        for n in range(1, 6):
            name = f"{cat}_{n}.jpg"
            _img(vqa / "images" / "Img" / name)
            train += [{"image": name, "conversations": [{"from": "human", "value": "Is the leaf healthy?"},
                                                        {"from": "gpt", "value": "No"}]},
                      {"image": name, "conversations": [{"from": "human", "value": "What is it?"},
                                                        {"from": "gpt", "value": cat.replace("_", " ")}]}]
    (vqa / "agri_llava_vqa_train.json").write_text(json.dumps(train))
    _img(vqa / "images" / "Img" / "wheat_rust_1.jpg")      # unseen category in test
    q = [{"question_id": 0, "image": "apple_scab_1.jpg", "question": "What is it?"},
         {"question_id": 1, "image": "wheat_rust_1.jpg", "question": "Is it healthy?"},
         {"question_id": 2, "image": "missing_9.jpg", "question": "?"}]
    a = [{"question_id": 0, "image": "apple_scab_1.jpg", "answer": "apple scab", "answer_type": "OPEN"},
         {"question_id": 1, "image": "wheat_rust_1.jpg", "answer": "No", "answer_type": "CLOSED"},
         {"question_id": 2, "image": "missing_9.jpg", "answer": "x", "answer_type": "OPEN"}]
    (vqa / "agri_llava_vqa_test_question.jsonl").write_text("\n".join(json.dumps(x) for x in q))
    (vqa / "agri_llava_vqa_test_answer.json").write_text(json.dumps(a))
    _img(inst / "Img" / "image1.jpg")
    (inst / "agri_llava_instruction_tuning.json").write_text(json.dumps([{"image": "image1.jpg", "conversations": [
        {"from": "human", "value": "Describe it\n<image>"}, {"from": "gpt", "value": "Brown spots."},
        {"from": "human", "value": "Cause?"}, {"from": "gpt", "value": "A fungus."}]}]))
    return vqa, inst


def test_prepare_end_to_end(tmp_path):
    vqa, inst = _raw(tmp_path)
    out = tmp_path / "processed"
    stats = prepare(vqa, out, inst, calib_fraction=0.2, seed=0)
    train, calib, test = (read_jsonl(out / f"{s}.jsonl") for s in ("train", "calib", "test"))
    assert stats["calib"] == len(calib) == 4          # 2 of 10 images x 2 questions
    assert stats["train_instruct"] == 2 and len(train) == 16 + 2
    assert not {r["image"] for r in train} & {r["image"] for r in calib}
    assert [r["question_id"] for r in calib] == list(range(4))
    assert stats["dropped_missing_image"] == {"vqa_test": 1}
    assert [r["unseen"] for r in test] == [False, True]
    assert stats["unseen_categories"] == ["wheat_rust"]
    second_turn = [r for r in train if r["source"] == "instruct"][1]
    assert second_turn["history"] == [["Describe it", "Brown spots."]]
    assert {r["answer_type"] for r in train if r["source"] == "vqa_train"} == {"OPEN", "CLOSED"}
    answers = json.loads((out / "test_answers.json").read_text())
    assert answers[0] == {"question_id": 0, "image": "apple_scab_1.jpg", "answer": "apple scab", "answer_type": "OPEN"}
    assert json.loads((out / "class_counts.json").read_text())["apple_scab"] > 0
