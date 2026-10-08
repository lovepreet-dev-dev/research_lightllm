import json

import pytest
import torch

from agrivlm.distill import TopKCacheWriter, TopKCache
from agrivlm.train.loop import TrainConfig, epoch_order, lr_lambda, train_loop
from agrivlm.train.student_kd import make_step, stack_teacher


def _toy(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Linear(3, 1)
    rows = [{"x": [float(i), 1.0, -float(i)], "y": 2.0 * i + 1.0} for i in range(12)]

    def step(batch):
        x = torch.tensor([r["x"] for r in batch])
        y = torch.tensor([r["y"] for r in batch])
        loss = ((model(x).squeeze(-1) - y) ** 2).mean()
        return loss, {"mse": loss.detach()}
    return model, rows, step


def _save(model):
    return lambda d: torch.save(model.state_dict(), f"{d}/model.pt")


def test_loop_reduces_loss_and_writes_logs(tmp_path):
    model, rows, step = _toy()
    before = step(rows)[0].item()
    cfg = TrainConfig(out_dir=str(tmp_path), lr=0.05, epochs=20, batch_size=4, grad_accum=1,
                      warmup_ratio=0.0, log_every=5, save_every=0, precision="fp32")
    out = train_loop(model.parameters(), rows, step, _save(model), cfg)
    assert step(rows)[0].item() < before * 0.5
    assert out["steps"] == 60 and (tmp_path / "final" / "model.pt").exists()
    assert json.loads((tmp_path / "train_log.jsonl").read_text().splitlines()[0])["step"] == 5


def test_resume_reproduces_uninterrupted_run(tmp_path):
    common = dict(lr=0.01, max_steps=6, batch_size=4, grad_accum=2, warmup_ratio=0.0,
                  log_every=100, precision="fp32", save_every=3)
    m1, rows, s1 = _toy()
    train_loop(m1.parameters(), rows, s1, _save(m1), TrainConfig(out_dir=str(tmp_path / "a"), **common))
    # pretend the job died after the step-3 checkpoint: restart from it in a fresh process
    ckpt = tmp_path / "a" / "checkpoint-3"
    m2, _, s2 = _toy(seed=123)                       # different init, overwritten by the checkpoint
    m2.load_state_dict(torch.load(ckpt / "model.pt"))
    out = train_loop(m2.parameters(), rows, s2, _save(m2),
                     TrainConfig(out_dir=str(tmp_path / "b"), **common), resume_from=str(ckpt))
    assert out["steps"] == 6
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_bad_batches_are_skipped(tmp_path):
    model, rows, step = _toy()
    calls = {"n": 0}

    def flaky(batch):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("cannot read image")
        return step(batch)
    cfg = TrainConfig(out_dir=str(tmp_path), max_steps=4, batch_size=4, grad_accum=1,
                      warmup_ratio=0.0, save_every=0, precision="fp32")
    out = train_loop(model.parameters(), rows, flaky, _save(model), cfg)
    assert out["bad_batches"] == 1 and out["steps"] == 4


def test_schedule_and_order():
    f = lr_lambda(warmup=2, total=10)
    assert f(0) == 0.5 and f(1) == 1.0 and f(10) == pytest.approx(0.0)
    assert epoch_order(10, 0, 0) == epoch_order(10, 0, 0) != epoch_order(10, 0, 1)


class FakeStudent:
    """Answer logits from a tiny embedding: lets make_step run without a real VLM."""
    vocab = 16

    def __init__(self):
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(self.vocab, self.vocab)

    def encode(self, row):
        return {"answer_ids": row["answer_ids"]}

    def collate(self, encoded):
        return encoded

    def answer_logits(self, batch):
        la = max(len(e["answer_ids"]) for e in batch)
        labels = torch.full((len(batch), la), -100)
        for i, e in enumerate(batch):
            labels[i, :len(e["answer_ids"])] = torch.tensor(e["answer_ids"])
        logits = self.emb(labels.clamp_min(0))
        return logits, labels, labels.ne(-100)


def _cache(tmp_path, rows, k=4, corrupt=None):
    with TopKCacheWriter(tmp_path, k=k, shared_vocab=16) as w:
        for r in rows:
            ids = r["answer_ids"] if r["id"] != corrupt else [9] * len(r["answer_ids"])
            lp = torch.log_softmax(torch.randn(len(ids), 16), -1).topk(k, -1)
            w.add(r["id"], ids, lp.indices, lp.values)
    return TopKCache(tmp_path)


def test_student_step_kd_and_mismatch(tmp_path):
    rows = [{"id": "a", "answer_ids": [1, 2, 3], "category": "rare"},
            {"id": "b", "answer_ids": [4, 5], "category": "common"}]
    cache = _cache(tmp_path, rows, corrupt="b")
    student = FakeStudent()
    step = make_step(student, "rkl", cache, alpha=0.1, lambda_ce=1.0, lambda_kd=1.0,
                     class_weights={"rare": 2.0, "common": 0.5})
    loss, metrics = step(rows)
    loss.backward()
    assert torch.isfinite(student.emb.weight.grad).all()
    assert metrics["kd_coverage"] == 0.5 and "kd" in metrics
    ids, lps, ok = stack_teacher(rows, [{"answer_ids": r["answer_ids"]} for r in rows], cache, 3, "cpu")
    assert ok.tolist() == [True, False] and ids.shape == (2, 3, 4) and torch.isfinite(lps).all()
    ce_only, m = make_step(student, "ce", None, 0.1, 1.0, 1.0, None)(rows)
    assert "kd" not in m and torch.isfinite(ce_only)
    with pytest.raises(ValueError):
        make_step(student, "rkl", None, 0.1, 1.0, 1.0, None)
