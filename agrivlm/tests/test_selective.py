import numpy as np
import pytest

from agrivlm.eval.selective import (
    aurc, auroc, cascade_curve, oracle_aurc, oracle_cascade_curve,
    random_cascade_curve, risk_coverage,
)


def test_risk_coverage_perfect_ranking():
    conf = np.array([0.9, 0.8, 0.2, 0.1])
    quality = np.array([1, 1, 0, 0])
    cov, risk = risk_coverage(conf, quality)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 0.5])
    assert aurc(conf, quality) == pytest.approx(oracle_aurc(quality))


def test_bad_confidence_has_worse_aurc_than_oracle():
    quality = np.array([1, 1, 0, 0, 1, 0])
    reversed_conf = 1.0 - quality
    assert aurc(reversed_conf, quality) > oracle_aurc(quality)


def test_auroc_extremes_and_ties():
    labels = np.array([1, 1, 0, 0])
    assert auroc([0.9, 0.8, 0.2, 0.1], labels) == pytest.approx(1.0)
    assert auroc([0.1, 0.2, 0.8, 0.9], labels) == pytest.approx(0.0)
    assert auroc([0.5, 0.5, 0.5, 0.5], labels) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [1, 1])


def test_cascade_curves():
    rng = np.random.default_rng(1)
    n = 400
    student = (rng.random(n) < 0.6).astype(float)
    teacher = np.maximum(student, (rng.random(n) < 0.8).astype(float))
    conf = student * 0.5 + rng.random(n) * 0.5          # informative but noisy
    rates = [0.0, 0.1, 0.3, 0.5, 1.0]
    ours = cascade_curve(conf, student, teacher, rates)
    rand = random_cascade_curve(student, teacher, rates)
    oracle = oracle_cascade_curve(student, teacher, rates)
    assert ours[0] == pytest.approx(student.mean()) and ours[-1] == pytest.approx(teacher.mean())
    assert np.all(oracle >= ours - 1e-12)
    assert np.all(ours[1:-1] > rand[1:-1])
