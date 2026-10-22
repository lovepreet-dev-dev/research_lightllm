| Model | seeds | Closed acc | Open F1 | p vs SFT (closed / open) |
|---|---|---|---|---|
| InternVL3-1B (zero-shot) | 1 | 75.2 | 10.5 |  |
| Qwen2.5-VL-3B (zero-shot) | 1 | 78.6 | 10.9 |  |
| Qwen2.5-VL-7B (zero-shot) | 1 | 73.8 | 11.2 |  |
| Qwen2.5-VL-7B + LoRA (teacher) | 1 | 92.2 | 47.9 |  |
| KD: FKL + CB | 1 | 87.9 | 40.0 |  |
| KD: FKL | 1 | 86.4 | 43.6 |  |
| KD: RKL + CB | 3 | 85.3 ± 2.0 | 39.4 ± 0.8 | 0.005 / 0.103 |
| KD: RKL | 3 | 87.2 ± 1.5 | 40.5 ± 1.6 | 0.644 / 0.284 |
| Student SFT + CB | 1 | 85.9 | 41.2 |  |
| Student SFT (CE) | 3 | 87.7 ± 1.5 | 41.8 ± 1.0 |  |
| KD: SKL + CB | 1 | 86.9 | 41.9 |  |
| KD: SKL | 1 | 88.3 | 42.7 |  |
| KD: SRKL + CB | 1 | 87.9 | 41.5 |  |
| KD: SRKL | 1 | 86.9 | 43.2 |  |
| On-policy KD: RKL + CB | 3 | 88.2 ± 0.7 | 42.2 ± 1.0 | 0.694 / 0.728 |
| On-policy KD: RKL | 1 | 86.4 | 41.0 |  |
| Student SFT (2x steps) | 1 | 87.4 | 43.2 |  |
| Farm-LightSeek (reported) | - | 85.9 | 28.7 |  |
| Agri-LLaVA-7B (reported) | - | - | 30.8 |  |
