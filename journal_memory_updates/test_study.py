import math

import numpy as np
import pytest

from audit import index
from prepare import group
from replay import first_added
from router import compare, fit, lower_tail, threshold, upper_bound
from study import evaluate


def test_boundary_and_ties():
    x = np.ones((149, 4))
    wrong = x.astype(bool)
    assert threshold(x[:-1], wrong[:-1]) == np.inf
    assert threshold(x, wrong) == 1
    assert not (x > threshold(x, wrong)).any()
    assert threshold(x, ~wrong) == -np.inf
    assert upper_bound(0, 149) < .02 < upper_bound(0, 148)


def test_order_statistics():
    for n in (149, 200, 400, 1000):
        scores = np.arange(n)[:, None]
        k = int(threshold(scores, np.ones_like(scores, bool))) + 1
        tail = sum(math.comb(n, i)*.98**i*.02**(n-i) for i in range(k, n+1))
        assert tail <= .05
        assert lower_tail(n, .02, n-k+1) > .05


def test_count_once_and_no_offset():
    base = np.zeros(153, int)
    true = base.copy()
    true[-2:] = [1, 2]
    expanded = np.tile(true[:, None], 4)
    expanded[149, [0, 2]] = 1
    scores = {"margin": np.ones_like(expanded)}
    result, _ = evaluate(base, expanded, scores, true, 149, true == 2, .02)
    stats = result["methods"]["margin"]
    assert stats["harmed"] == 1 and stats["old_correct"] == 2
    assert stats["cumulative_harm"] == [1, 1, 1, 1]


def test_predictions_independent_of_query_order():
    data = np.eye(3)[[0,1,2,0,1,0,2,1]]
    def predict(ids):
        return compare(data, np.array(["a","b","a"]), {0:[0],1:[1]}, {2:[2]}, [3,4], np.array([0,1]), ids)
    before, after, x = predict([5,6,7])
    assert list(after) == [0,2,1]
    for original, reversed_output in zip((before,after,x), predict([7,6,5])):
        np.testing.assert_allclose(original, reversed_output[::-1])
    with pytest.raises(ValueError):
        predict([0])
    with pytest.raises(ValueError):
        predict([3])


def test_missing_reference_and_bad_input():
    with pytest.raises(ValueError):
        compare(np.eye(4), np.array(["h"]*4), {0:[0]}, {1:[1]}, [2], np.array([3]), [3])
    with pytest.raises(ValueError):
        threshold(np.array([[np.nan]]), np.ones((1,1)))
    with pytest.raises(ValueError):
        index([{"id":1},{"id":1}], "id")
    with pytest.raises(ValueError):
        first_added([], {1})


def test_transitive_hash_components():
    rows = [dict(pixel=str(i), source=None, hash=v) for i,v in enumerate([0, 63, 4095, 2**64-1])]
    assert group(rows)[0] == [0,0,0,3]


def test_constant_features_and_balancing():
    x = np.array([[1.,1.],[1.,1.],[0.,1.]])
    fitted = fit(x, np.array([1.,1.,0.]))
    assert fitted.score(x)[0] > 0 > fitted.score(x)[2]
    assert fitted.weights[-1] == 0


def test_simulated_calibration():
    n = 500
    rng = np.random.default_rng(1441)
    order = int(threshold(np.arange(n)[:, None], np.ones((n, 1), bool)))
    samples = np.partition(rng.random((5000, n)), order, axis=1)[:, order]
    observed = np.mean(samples < .98)
    exact = lower_tail(n, .02, n-1-order)
    assert abs(observed-exact) < .012
    assert np.mean(samples < .99) > observed
