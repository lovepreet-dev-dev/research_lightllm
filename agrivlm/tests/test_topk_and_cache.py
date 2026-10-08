import math

import pytest
import torch

from agrivlm.distill import (
    TopKCache, TopKCacheWriter, distillation_loss, sequence_cross_entropy,
    topk_distillation_loss,
)


def _topk(teacher_logits, k):
    lp = torch.log_softmax(teacher_logits, -1)
    v, i = lp.topk(k, -1)
    return i, v


@pytest.mark.parametrize("kind", ["fkl", "rkl", "skl", "srkl"])
def test_topk_with_full_vocab_matches_full_loss(kind):
    torch.manual_seed(0)
    s, t = torch.randn(2, 4, 12), torch.randn(2, 4, 12)
    mask = torch.ones(2, 4, dtype=torch.bool)
    ids, lps = _topk(t, 12)
    full = distillation_loss(s, t, mask, kind)
    coarse = topk_distillation_loss(s, ids, lps, mask, kind)
    assert coarse.item() == pytest.approx(full.item(), rel=1e-3, abs=1e-4)


@pytest.mark.parametrize("kind", ["fkl", "rkl"])
def test_topk_never_exceeds_full_divergence(kind):
    torch.manual_seed(1)
    s, t = torch.randn(3, 5, 50) * 2, torch.randn(3, 5, 50) * 2
    mask = torch.ones(3, 5, dtype=torch.bool)
    ids, lps = _topk(t, 8)
    assert topk_distillation_loss(s, ids, lps, mask, kind).item() <= distillation_loss(s, t, mask, kind).item() + 1e-5


def test_topk_gradient_and_masking():
    s = torch.randn(2, 3, 20, requires_grad=True)
    ids, lps = _topk(torch.randn(2, 3, 20), 5)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    topk_distillation_loss(s, ids, lps, mask, "rkl").backward()
    assert torch.isfinite(s.grad).all()
    assert torch.all(s.grad[0, 2] == 0) and torch.all(s.grad[1, 1:] == 0)


def test_topk_rejects_bad_inputs():
    s = torch.randn(1, 2, 10)
    ids, lps = _topk(torch.randn(1, 2, 10), 3)
    m = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError):
        topk_distillation_loss(s, ids, lps[..., :2], m)
    with pytest.raises(ValueError):
        topk_distillation_loss(s, ids + 100, lps, m)


def test_weighted_cross_entropy():
    logits = torch.randn(2, 3, 7)
    labels = torch.tensor([[1, 2, -100], [3, -100, -100]])
    only_first = sequence_cross_entropy(logits[:1], labels[:1], sample_weights=torch.tensor([1.0]))
    weighted = sequence_cross_entropy(logits, labels, sample_weights=torch.tensor([1.0, 0.0]))
    assert weighted.item() == pytest.approx(only_first.item(), rel=1e-6)
    plain = sequence_cross_entropy(logits, labels)
    manual = torch.nn.functional.cross_entropy(logits.reshape(-1, 7), labels.reshape(-1), ignore_index=-100)
    assert plain.item() == pytest.approx(manual.item(), rel=1e-6)


def test_cache_roundtrip(tmp_path):
    with TopKCacheWriter(tmp_path, k=3, shared_vocab=100, teacher="t", shard_size=2) as w:
        for n in range(5):
            w.add(f"ex{n}", [n, n + 1], torch.tensor([[1, 2, 3], [4, 5, 6]]),
                  torch.log(torch.tensor([[0.5, 0.3, 0.1], [0.6, 0.2, 0.1]])))
        with pytest.raises(ValueError):
            w.add("ex0", [1, 2], torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3))
        with pytest.raises(ValueError):
            w.add("bad", [1], torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3))
    c = TopKCache(tmp_path)
    assert len(c) == 5 and c.k == 3 and c.meta["shards"] == 3 and "ex4" in c
    rec = c.get("ex3")
    assert rec["answer_ids"].tolist() == [3, 4]
    assert rec["topk_ids"].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert rec["topk_logprobs"].float()[0, 0].item() == pytest.approx(math.log(0.5), abs=1e-3)
