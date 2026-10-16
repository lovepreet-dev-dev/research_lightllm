"""On-disk cache of the teacher's top-k next-token distribution (offline KD).

Teacher and student do not fit on one 40 GB GPU slice together, so the teacher runs
once over the training answers and its top-k log-probabilities are stored; the student
then trains alone against this cache.

Layout of a cache directory::

    meta.json          {"k", "shared_vocab", "teacher", "n", "shards"}
    index.json         {example_id: [shard, position]}
    shard_00000.pt     list of {"id", "answer_ids" int32 (L,), "topk_ids" int32 (L, k),
                                "topk_logprobs" float16 (L, k)}

Size: ~6 bytes x k per answer token; 30k answers x 40 tokens x k=32 is about 230 MB.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


class TopKCacheWriter:
    def __init__(self, out_dir: str | Path, k: int, shared_vocab: int,
                 teacher: str = "", shard_size: int = 2000):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.k, self.shared_vocab, self.teacher = k, shared_vocab, teacher
        self.shard_size = shard_size
        self._buffer: list[dict] = []
        self._index: dict[str, list[int]] = {}
        self._shards = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def add(self, example_id: str, answer_ids, topk_ids: torch.Tensor,
            topk_logprobs: torch.Tensor) -> None:
        answer_ids = torch.as_tensor(answer_ids, dtype=torch.int32).cpu()
        if topk_ids.shape != topk_logprobs.shape or topk_ids.shape != (len(answer_ids), self.k):
            raise ValueError(f"expected top-k tensors of shape ({len(answer_ids)}, {self.k})")
        if example_id in self._index or any(r["id"] == example_id for r in self._buffer):
            raise ValueError(f"duplicate example id {example_id}")
        self._buffer.append({
            "id": example_id,
            "answer_ids": answer_ids,
            "topk_ids": topk_ids.to(torch.int32).cpu(),
            "topk_logprobs": topk_logprobs.to(torch.float16).cpu(),
        })
        if len(self._buffer) >= self.shard_size:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        name = f"shard_{self._shards:05d}.pt"
        torch.save(self._buffer, self.dir / name)
        for pos, rec in enumerate(self._buffer):
            self._index[rec["id"]] = [self._shards, pos]
        self._shards += 1
        self._buffer = []

    def close(self) -> None:
        self._flush()
        with open(self.dir / "index.json", "w") as f:
            json.dump(self._index, f)
        with open(self.dir / "meta.json", "w") as f:
            json.dump({"k": self.k, "shared_vocab": self.shared_vocab, "teacher": self.teacher,
                       "n": len(self._index), "shards": self._shards}, f, indent=1)


class TopKCache:
    """Read access. Shards are loaded on first use and kept: training visits examples in
    random order, and the whole cache is a few hundred MB."""

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        with open(self.dir / "meta.json") as f:
            self.meta = json.load(f)
        with open(self.dir / "index.json") as f:
            self.index = {k: tuple(v) for k, v in json.load(f).items()}
        self.k = int(self.meta["k"])
        self._shards: dict[int, list[dict]] = {}

    def __len__(self) -> int:
        return len(self.index)

    def __contains__(self, example_id: str) -> bool:
        return example_id in self.index

    def get(self, example_id: str) -> dict:
        shard, pos = self.index[example_id]
        if shard not in self._shards:
            self._shards[shard] = torch.load(self.dir / f"shard_{shard:05d}.pt",
                                             weights_only=True)
        return self._shards[shard][pos]
