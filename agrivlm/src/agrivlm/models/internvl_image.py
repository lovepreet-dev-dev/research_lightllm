"""InternVL image preprocessing (dynamic tiling), without torchvision.

Follows the reference ``load_image`` in the InternVL2.5 model card: the image is cut
into up to ``max_num`` 448x448 tiles whose grid best matches its aspect ratio, plus a
thumbnail of the whole image, each normalised with ImageNet statistics. PIL's bicubic
resize matches torchvision's ``Resize(..., BICUBIC)`` on PIL inputs.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_diff, best = float("inf"), (1, 1)
    area = width * height
    for ratio in target_ratios:
        diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if diff < best_diff:
            best_diff, best = diff, ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best = ratio
    return best


def dynamic_tiles(image: Image.Image, min_num: int = 1, max_num: int = 12,
                  image_size: int = 448, use_thumbnail: bool = True) -> list[Image.Image]:
    width, height = image.size
    target_ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                            for i in range(1, n + 1) for j in range(1, n + 1)
                            if min_num <= i * j <= max_num}, key=lambda r: r[0] * r[1])
    ratio = _closest_aspect_ratio(width / height, target_ratios, width, height, image_size)
    tw, th = image_size * ratio[0], image_size * ratio[1]
    resized = image.resize((tw, th), Image.BICUBIC)
    cols = tw // image_size
    tiles = [resized.crop(((i % cols) * image_size, (i // cols) * image_size,
                           (i % cols + 1) * image_size, (i // cols + 1) * image_size))
             for i in range(ratio[0] * ratio[1])]
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size), Image.BICUBIC))
    return tiles


def to_tensor(tile: Image.Image, image_size: int = 448) -> torch.Tensor:
    if tile.size != (image_size, image_size):
        tile = tile.resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(tile.convert("RGB"), dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def load_pixel_values(path: str, max_num: int = 12, image_size: int = 448) -> torch.Tensor:
    """(num_tiles, 3, image_size, image_size) float32 tensor."""
    image = Image.open(path).convert("RGB")
    tiles = dynamic_tiles(image, max_num=max_num, image_size=image_size, use_thumbnail=True)
    return torch.stack([to_tensor(t, image_size) for t in tiles])
