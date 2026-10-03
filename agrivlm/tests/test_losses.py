import math

import numpy as np
import pytest
import torch

from agrivlm.distill import (
    class_balanced_weights, distillation_loss, per_sample_weights,
    shift_for_causal_lm, token_divergence,
)


def _np_kl(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sum(a * (np.log(a) - np.log(b))))


def _logits(probs):
    return torch.log(torch.tensor(probs, dtype=torch.float64))


@pytest.mark.parametrize("kind", ["fkl", "rkl", "skl", "srkl"])
def test_zero_when_identical(kind):
    x = torch.randn(2, 5, 11)
    assert torch.allclose(token_divergence(x, x.clone(), kind), torch.zeros(2, 5), atol=1e-6)


def test_matches_manual_kl():
    p = [0.7, 0.2, 0.1]
    q = [0.4, 0.4, 0.2]
    s, t = _logits(q)[None], _logits(p)[None]
    assert token_divergence(s, t, "fkl").item() == pytest.approx(_np_kl(p, q), rel=1e-5)
    assert token_divergence(s, t, "rkl").item() == pytest.approx(_np_kl(q, p), rel=1e-5)


def test_skew_alpha_zero_recovers_plain_divergence():
    s, t = torch.randn(3, 4, 9), torch.randn(3, 4, 9)
    assert torch.allclose(token_divergence(s, t, "skl", alpha=0.0), token_divergence(s, t, "fkl"), atol=1e-6)
    assert torch.allclose(token_divergence(s, t, "srkl", alpha=0.0), token_divergence(s, t, "rkl"), atol=1e-6)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_skew_is_bounded_by_convexity(alpha):
    # KL(p || a p + (1-a) q) <= (1-a) KL(p || q): skewing keeps the loss finite and smaller.
    s, t = torch.randn(4, 6, 13) * 3, torch.randn(4, 6, 13) * 3
    assert torch.all(token_divergence(s, t, "skl", alpha) <= (1 - alpha) * token_divergence(s, t, "fkl") + 1e-5)
    assert torch.all(token_divergence(s, t, "srkl", alpha) <= (1 - alpha) * token_divergence(s, t, "rkl") + 1e-5)


def test_reverse_kl_is_mode_seeking_forward_kl_is_mode_covering():
    # Teacher splits mass between two answers; token 3 is something the teacher would never say.
    p = [0.5, 0.5 - 1e-6, 1e-6]
    q_one_mode = [1 - 2e-6, 1e-6, 1e-6]     # commits to one valid answer
    q_spread = [0.34, 0.33, 0.33]           # hedges, putting mass on the invalid token
    t = _logits(p)[None]
    fkl = {n: token_divergence(_logits(q)[None], t, "fkl").item() for n, q in [("one", q_one_mode), ("spread", q_spread)]}
    rkl = {n: token_divergence(_logits(q)[None], t, "rkl").item() for n, q in [("one", q_one_mode), ("spread", q_spread)]}
    assert fkl["spread"] < fkl["one"]   # forward KL prefers hedging onto the invalid token
    assert rkl["one"] < rkl["spread"]   # reverse KL prefers staying where the teacher has mass


def test_teacher_padding_rows_are_ignored():
    s = torch.randn(2, 3, 10)
    t = torch.randn(2, 3, 10)
    t_padded = torch.cat([t, torch.full((2, 3, 4), -1e4)], dim=-1)  # like 152064 vs 151936
    for kind in ["fkl", "rkl", "skl", "srkl"]:
        assert torch.allclose(token_divergence(s, t, kind), token_divergence(s, t_padded, kind), atol=1e-6)


def test_mask_excludes_padding_positions():
    s, t = torch.randn(2, 5, 7), torch.randn(2, 5, 7)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    base = distillation_loss(s, t, mask, "rkl")
    s2 = s.clone()
    s2[0, 3:] = torch.randn(2, 7) * 100  # change only masked-out positions
    assert distillation_loss(s2, t, mask, "rkl").item() == pytest.approx(base.item(), rel=1e-6)


def test_gradients_reach_student_not_teacher():
    s = torch.randn(2, 4, 8, requires_grad=True)
    t = torch.randn(2, 4, 8, requires_grad=True)
    distillation_loss(s, t, torch.ones(2, 4, dtype=torch.bool), "srkl").backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert t.grad is None


def test_temperature_squared_scaling():
    s, t, m = torch.randn(1, 3, 6), torch.randn(1, 3, 6), torch.ones(1, 3, dtype=torch.bool)
    raw = distillation_loss(s, t, m, "fkl", temperature=2.0, scale_by_temperature_sq=False)
    scaled = distillation_loss(s, t, m, "fkl", temperature=2.0)
    assert scaled.item() == pytest.approx(4.0 * raw.item(), rel=1e-6)


def test_zero_sample_weight_removes_a_sequence():
    s, t, m = torch.randn(2, 3, 6), torch.randn(2, 3, 6), torch.ones(2, 3, dtype=torch.bool)
    only_first = distillation_loss(s[:1], t[:1], m[:1], "rkl")
    weighted = distillation_loss(s, t, m, "rkl", sample_weights=torch.tensor([1.0, 0.0]))
    assert weighted.item() == pytest.approx(only_first.item(), rel=1e-6)


def test_invalid_arguments():
    x = torch.randn(1, 2, 5)
    with pytest.raises(ValueError):
        token_divergence(x, x, "js")
    with pytest.raises(ValueError):
        token_divergence(x, x, "skl", alpha=1.0)
    with pytest.raises(ValueError):
        token_divergence(x, torch.randn(1, 3, 5), "fkl")


def test_class_balanced_weights():
    counts = {"common_leaf_spot": 5000, "rare_rust": 20}
    w = class_balanced_weights(counts, beta=0.999)
    assert w["rare_rust"] > w["common_leaf_spot"]
    assert np.mean(list(w.values())) == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in class_balanced_weights(counts, beta=0.0).values())
    t = per_sample_weights(["rare_rust", "unknown"], w, default=1.0)
    assert t[0].item() == pytest.approx(w["rare_rust"]) and t[1].item() == 1.0


def test_shift_for_causal_lm():
    logits = torch.randn(2, 6, 9)
    labels = torch.tensor([[-100, -100, 5, 6, 7, 8], [-100, 1, 2, 3, -100, -100]])
    sl, lab, mask = shift_for_causal_lm(logits, labels)
    assert sl.shape == (2, 5, 9) and lab.shape == (2, 5)
    assert mask.tolist() == [[False, True, True, True, True], [True, True, True, False, False]]
