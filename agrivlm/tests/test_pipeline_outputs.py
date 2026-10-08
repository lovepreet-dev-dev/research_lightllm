import json
import math

import numpy as np
import pytest

from agrivlm.analysis import analyze, write_outputs
from agrivlm.data import read_jsonl
from agrivlm.infer.predict import confidence_fields, run_predictions, score_file
from agrivlm.report import main as report_main
from agrivlm.routing.policy import CostModel
from agrivlm.utils import parse_args


class FakeModel:
    def __init__(self, answers):
        self.answers = answers

    def generate(self, row, max_new_tokens=128):
        ans = self.answers[row["id"]]
        yes_no = ans in {"Yes", "No"}
        return {"answer": ans, "n_tokens": 2, "token_logprobs": [math.log(0.9), math.log(0.5)],
                "first_is_yes_no": yes_no, "logit_yes": 3.0 if ans == "Yes" else -1.0,
                "logit_no": 1.0 if yes_no else 0.0}


def test_confidence_fields():
    f = confidence_fields({"token_logprobs": [math.log(0.5), math.log(0.5)], "first_is_yes_no": False})
    assert f["conf"] == pytest.approx(0.5) and f["conf_yesno"] is None
    f = confidence_fields({"token_logprobs": [math.log(0.9)], "first_is_yes_no": True,
                           "logit_yes": 2.0, "logit_no": 0.0})
    assert f["conf"] == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert confidence_fields({"token_logprobs": []})["conf"] == 0.0


def test_run_predictions_resume_order_and_score(tmp_path):
    rows = [{"id": f"test:{i}", "question_id": i} for i in range(3)]
    gt = [{"question_id": 0, "image": "a_1.jpg", "answer": "Yes", "answer_type": "CLOSED"},
          {"question_id": 1, "image": "a_1.jpg", "answer": "apple scab", "answer_type": "OPEN"},
          {"question_id": 2, "image": "a_1.jpg", "answer": "No", "answer_type": "CLOSED"}]
    model = FakeModel({"test:0": "Yes", "test:1": "apple scab", "test:2": "Yes"})
    out = tmp_path / "p.jsonl"
    run_predictions(model, rows[:1], out)                      # partial run
    preds = run_predictions(model, list(reversed(rows)), out)  # resume, different order
    assert [p["question_id"] for p in preds] == [2, 1, 0]
    assert len(read_jsonl(out)) == 3
    ans = tmp_path / "answers.json"
    ans.write_text(json.dumps(gt))
    res = score_file(ans, preds, tmp_path / "s.json")
    assert res["official"]["closed_accuracy"] == pytest.approx(50.0)
    assert res["official"]["open_f1"] == pytest.approx(100.0)


def _synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    answers, student, teacher, rows = [], [], [], []
    for q in range(n):
        s_ok = rng.random() < 0.6
        t_ok = s_ok or rng.random() < 0.7
        answers.append({"question_id": q, "image": "c_1.jpg", "answer": "Yes", "answer_type": "CLOSED"})
        conf = (0.35 if s_ok else 0.0) + 0.65 * rng.random()   # informative, overlapping
        student.append({"question_id": q, "answer": "Yes" if s_ok else "No", "conf": conf})
        teacher.append({"question_id": q, "answer": "Yes" if t_ok else "No", "conf": 1.0})
        rows.append({"question_id": q, "unseen": not s_ok and rng.random() < 0.5})
    return answers, student, teacher, rows


def test_escalation_analysis(tmp_path):
    answers, student, teacher, rows = _synthetic()
    cal_answers, cal_student, _, _ = _synthetic(seed=1)
    cost = CostModel(edge_latency_s=0.4, cloud_latency_s=1.5, network_rtt_s=0.3, uplink_bytes=200_000)
    res = analyze(answers, student, teacher, test_rows=rows, calib_answers=cal_answers,
                  calib_student=cal_student, cost=cost)
    assert res["beats_random_at_every_rate"]
    assert res["aurc"] > res["oracle_aurc"]          # noisy confidence is worse than oracle
    assert res["unseen_auroc"] > 0.5
    b20 = next(b for b in res["calibrated_budgets"] if b["target_rate"] == 0.2)
    assert abs(b20["realised_rate"] - 0.2) < 0.1
    assert res["student_quality"] <= b20["system_quality"] <= res["teacher_quality"]
    assert b20["cost"]["mean_latency_s"] > 0.4
    write_outputs(res, tmp_path / "escalation_x")
    assert (tmp_path / "escalation_x" / "cascade_curves.csv").read_text().startswith("escalation_rate")


def test_report_collects_everything(tmp_path):
    (tmp_path / "preds").mkdir()
    (tmp_path / "preds" / "student_rkl_test.scores.json").write_text(json.dumps({
        "official": {"closed_accuracy": 84.0, "open_f1": 30.1}, "strict": {"closed_accuracy": 83.0},
        "n": 10, "mean_latency_s": 0.4}))
    answers, student, teacher, rows = _synthetic()
    write_outputs(analyze(answers, student, teacher, test_rows=rows), tmp_path / "escalation_rkl")
    text = report_main(["--root", str(tmp_path), "--out", str(tmp_path / "RESULTS.md")])
    assert "student_rkl_test" in text and "30.1" in text and "escalation_rkl" in text


def test_yaml_config_defaults_and_typos(tmp_path):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="ce")
    p.add_argument("--lr", type=float, default=1.0)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("kind: rkl\nlr: 0.5\n")
    args = parse_args(p, ["--config", str(cfg), "--lr", "0.1"])
    assert args.kind == "rkl" and args.lr == 0.1
    req = argparse.ArgumentParser()
    req.add_argument("--student", required=True)
    cfg.write_text("student: preds.jsonl\n")
    assert parse_args(req, ["--config", str(cfg)]).student == "preds.jsonl"
    cfg.write_text("kindd: rkl\n")
    p2 = argparse.ArgumentParser()
    p2.add_argument("--kind", default="ce")
    with pytest.raises(SystemExit):
        parse_args(p2, ["--config", str(cfg)])
