import math

import torch
from PIL import Image

from agrivlm.models.base import gather_answer_positions, pad_sequences, summarize_generation
from agrivlm.models.internvl_image import dynamic_tiles, load_pixel_values


def test_gather_answer_positions_alignment():
    # seq 0: prompt [10, 11], answer [12, 13]; seq 1: prompt [20], answer [21] + padding
    labels = torch.tensor([[-100, -100, 12, 13], [-100, 21, -100, -100]])
    states = torch.arange(2 * 4 * 1, dtype=torch.float).reshape(2, 4, 1)
    out, lab, mask = gather_answer_positions(states, labels)
    # position t predicts token t+1: answer 12 is predicted by state at t=1
    assert out[:, :, 0].tolist() == [[1.0, 2.0], [4.0, 0.0]]
    assert lab.tolist() == [[12, 13], [21, -100]]
    assert mask.tolist() == [[True, True], [True, False]]


def test_pad_sequences():
    out = pad_sequences([torch.tensor([1, 2, 3]), torch.tensor([4])], value=0)
    assert out.tolist() == [[1, 2, 3], [4, 0, 0]]


class FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


def test_summarize_generation_stops_at_eos_and_scores():
    vocab = 6
    logits = [torch.zeros(vocab) for _ in range(3)]
    logits[0][2] = 5.0            # token 2 = "Yes"
    new_ids = torch.tensor([2, 4, 5])  # 5 = eos
    rec = summarize_generation(new_ids, logits, FakeTok(), eos_ids=[5], yes_ids=[2], no_ids=[3])
    assert rec["answer"] == "2 4" and rec["n_tokens"] == 2
    expected = math.log(math.exp(5) / (math.exp(5) + 5))
    assert rec["token_logprobs"][0] == expected or abs(rec["token_logprobs"][0] - expected) < 1e-5
    assert abs(rec["token_logprobs"][1] - math.log(1 / 6)) < 1e-5
    assert rec["first_is_yes_no"] and rec["logit_yes"] == 5.0 and rec["logit_no"] == 0.0


def test_internvl_tiling(tmp_path):
    wide = Image.new("RGB", (900, 450))
    tiles = dynamic_tiles(wide, max_num=6, image_size=448)
    assert len(tiles) == 3 and all(t.size == (448, 448) for t in tiles)   # 2x1 grid + thumbnail
    p = tmp_path / "x.jpg"
    Image.new("RGB", (300, 300), (10, 200, 30)).save(p)
    px = load_pixel_values(str(p), max_num=6)
    assert px.shape == (1, 3, 448, 448) and px.dtype == torch.float32
