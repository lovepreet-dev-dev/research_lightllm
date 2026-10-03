import math

import numpy as np
import pytest

from agrivlm.routing import (
    CostModel, batch_sequence_confidence, calibrate_threshold, cascade_scores,
    entropy_confidence, escalate_lowest, route, sequence_confidence, yes_no_confidence,
)


def test_sequence_confidence_methods():
    lp = [math.log(0.9), math.log(0.5), math.log(0.8)]
    assert sequence_confidence(lp, "mean_prob") == pytest.approx((0.9 * 0.5 * 0.8) ** (1 / 3))
    assert sequence_confidence(lp, "min_prob") == pytest.approx(0.5)
    assert batch_sequence_confidence([lp, [0.0]]).tolist() == pytest.approx([(0.36) ** (1 / 3), 1.0])


@pytest.mark.parametrize("bad", [[], [0.2], [[0.0]]])
def test_sequence_confidence_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        sequence_confidence(bad)


def test_entropy_confidence_extremes():
    v = 1000
    assert entropy_confidence([0.0, 0.0], v) == pytest.approx(1.0)
    assert entropy_confidence([math.log(v)], v) == pytest.approx(0.0)


def test_yes_no_confidence():
    assert yes_no_confidence(2.0, 2.0) == pytest.approx(0.5)
    assert yes_no_confidence(10.0, -10.0) > 0.99
    assert yes_no_confidence(np.array([1.0, -1.0]), np.array([-1.0, 1.0])).tolist() == pytest.approx([0.8808, 0.8808], abs=1e-4)


def test_calibrate_threshold_hits_target_rate():
    rng = np.random.default_rng(0)
    conf = rng.random(10_000)
    for rate in [0.05, 0.2, 0.5]:
        realised = route(conf, calibrate_threshold(conf, rate)).mean()
        assert realised == pytest.approx(rate, abs=0.002)
    assert calibrate_threshold(conf, 0.0) == float("-inf")
    assert route(conf, calibrate_threshold(conf, 1.0)).all()


def test_escalate_lowest_exact_count_and_selection():
    conf = np.array([0.9, 0.1, 0.5, 0.3, 0.7])
    mask = escalate_lowest(conf, 0.4)
    assert mask.sum() == 2 and set(np.flatnonzero(mask)) == {1, 3}
    assert not escalate_lowest(conf, 0.0).any() and escalate_lowest(conf, 1.0).all()


def test_cascade_scores():
    assert cascade_scores([1, 0, 0], [0, 1, 1], [False, True, False]).tolist() == [1, 1, 0]
    with pytest.raises(ValueError):
        cascade_scores([1, 0], [1, 0, 1], [True, False])


def test_cost_model():
    cm = CostModel(edge_latency_s=0.2, cloud_latency_s=1.0, network_rtt_s=0.3, uplink_bytes=200_000)
    out = cm.summarise(np.array([True, False, False, False]))
    assert out["escalation_rate"] == 0.25
    assert out["mean_latency_s"] == pytest.approx(0.2 + 0.25 * 1.3)
    assert out["uplink_bytes_per_query"] == pytest.approx(50_000)
