import numpy as np
import pytest

from agrivlm.monitor import (CLOUD, EDGE, EXPERT, CaseMemory, answer_support, conformal_pvalues, first_alarm,
                             loo_familiarity, mixture_martingale, online_pvalues, three_way_route, token_f1,
                             topk_mean)


def _unit(rows):
    x = np.asarray(rows, dtype=float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_topk_mean_and_exclusion():
    s = np.array([[0.9, 0.1, 0.5], [0.2, -np.inf, 0.4]])
    assert topk_mean(s, 1).tolist() == pytest.approx([0.9, 0.4])
    assert topk_mean(s, 2).tolist() == pytest.approx([0.7, 0.3])
    with pytest.raises(ValueError):
        topk_mean(np.array([[0.1, -np.inf]]), 2)


def test_loo_familiarity_leaves_out_self_and_group():
    e = _unit([[1, 0], [1, 0.01], [0, 1]])
    f = loo_familiarity(e, k=1)
    assert f[0] == pytest.approx(f[1]) and f[0] > 0.99 and f[2] < 0.1
    g = loo_familiarity(e, k=1, groups=["a", "a", "b"])   # rows 0 and 1 are the same image
    assert g[0] < 0.1


def test_case_memory_search_add_subset():
    m = CaseMemory(_unit([[1, 0], [0, 1]]), ["x", "y"], [[{"question": "q", "answer": "rust"}], []])
    idx, sim = m.nearest(np.array([0.9, 0.1]), k=2)
    assert idx[0].tolist() == [0, 1] and sim[0, 0] > sim[0, 1]
    assert m.familiarity(np.array([[0.0, 1.0]]), exclude_ids=[{"y"}])[0] == pytest.approx(0.0)
    m2 = m.add(_unit([[1, 1]]), ["z"], [[{"question": "q", "answer": "blight"}]])
    assert len(m2) == 3 and len(m) == 2 and m2.cases[2][0]["answer"] == "blight"
    assert m2.subset([True, False, True]).image_ids == ["x", "z"]
    with pytest.raises(ValueError):
        CaseMemory(_unit([[1, 0], [0, 1]]), ["x", "x"])


def test_token_f1_and_support():
    assert token_f1("Apple scab", "apple scab.") == pytest.approx(1.0)
    assert token_f1("brown spot", "leaf blight") == 0.0
    assert answer_support("Yes", ["yes", "No"], [3, 1]) == pytest.approx(0.75)
    assert answer_support("rice blast", ["Rice blast", "brown spot"], [1, 1]) == pytest.approx(0.5)
    assert answer_support("No", ["brown spot"], [1]) == 0.0
    with pytest.raises(ValueError):
        answer_support("x", ["y"], [0])


def test_conformal_pvalues_valid_and_ordered():
    rng = np.random.default_rng(0)
    cal = rng.normal(size=2000)
    test = rng.normal(size=20000)
    p = conformal_pvalues(cal, test)
    for a in (0.05, 0.1, 0.2):
        assert (p <= a).mean() == pytest.approx(a, abs=0.02)
    assert conformal_pvalues([0.0, 1.0, 2.0], [5.0])[0] == pytest.approx(0.25)   # strangest -> 1/(n+1)
    assert conformal_pvalues([0.0, 1.0, 2.0], [-5.0])[0] == pytest.approx(1.0)


def test_martingale_false_alarm_and_detection():
    rng = np.random.default_rng(1)
    alarms = 0
    for _ in range(200):   # exchangeable stream: alarm rate at 1/delta = 20 must stay below delta = 0.05
        cal, stream = rng.normal(size=200), rng.normal(size=300)
        if first_alarm(mixture_martingale(online_pvalues(cal, stream, rng)), 20) is not None:
            alarms += 1
    assert alarms / 200 <= 0.08
    cal = rng.normal(size=200)
    stream = np.concatenate([rng.normal(size=100), rng.normal(3.0, 1.0, size=100)])   # shift at t = 100
    t = first_alarm(mixture_martingale(online_pvalues(cal, stream, rng)), 20)
    assert t is not None and 100 <= t < 140
    assert first_alarm(np.log([1.0, 30.0]), 20) == 1
    assert first_alarm(np.log([0.01, 0.2]), 10, cusum=True) == 1    # 0.2 / 0.01 = 20


def test_three_way_route():
    r = three_way_route([0.01, 0.5, 0.5], [0.9, 0.2, 0.9], alpha=0.05, conf_threshold=0.5)
    assert r.tolist() == [EXPERT, CLOUD, EDGE]
