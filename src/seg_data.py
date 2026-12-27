"""Dataset and augmentation for semantic segmentation (U-Net, DeepLabV3+).

Uses exactly the same split as YOLO: images from data/processed/yolo/<split>/images and the
pixel masks from data/processed/masks/<split> (0 = background, 1..4 = classes).

Training: random scale 0.75-1.25, random 512x512 crop at native resolution (padding marked
'ignore' = 255 so it never counts in the loss), flips, 90-degree rotations (fabric has no "up"),
mild brightness/contrast/saturation jitter. No down-scaling of whole images: the median needle
mark is only ~35 px, and shrinking the image would erase it.
Evaluation: the full image at native resolution, padded to a multiple of 32.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from common import list_images, load_rgb

IGNORE = 255
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, matches the pretrained encoders
STD = np.array([0.229, 0.224, 0.225], np.float32)
PAD_RGB = tuple(int(round(v * 255)) for v in MEAN)  # pads become ~0 after normalisation


def to_tensor(img: Image.Image) -> torch.Tensor:
    x = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def pad_to(img: Image.Image, mask: Image.Image | None, w: int, h: int):
    """Pad on the right/bottom to at least w x h (image with mean colour, mask with IGNORE)."""
    W, H = img.size
    if W >= w and H >= h:
        return img, mask
    nw, nh = max(W, w), max(H, h)
    out = Image.new("RGB", (nw, nh), PAD_RGB)
    out.paste(img, (0, 0))
    if mask is not None:
        m = Image.new("L", (nw, nh), IGNORE)
        m.paste(mask, (0, 0))
        mask = m
    return out, mask


def augment(img: Image.Image, mask: Image.Image, crop: int, rng: random.Random,
            scale=(0.75, 1.25), jitter: float = 0.2):
    s = rng.uniform(*scale)
    W, H = img.size
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    img = img.resize((nw, nh), Image.BILINEAR)
    mask = mask.resize((nw, nh), Image.NEAREST)
    img, mask = pad_to(img, mask, crop, crop)
    W, H = img.size
    x0, y0 = rng.randint(0, W - crop), rng.randint(0, H - crop)
    img = img.crop((x0, y0, x0 + crop, y0 + crop))
    mask = mask.crop((x0, y0, x0 + crop, y0 + crop))
    ops = []
    if rng.random() < 0.5:
        ops.append(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        ops.append(Image.Transpose.FLIP_TOP_BOTTOM)
    k = rng.randint(0, 3)
    ops += [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270][k:k + 1]
    for op in ops:
        if op is not None:
            img, mask = img.transpose(op), mask.transpose(op)
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = enh(img).enhance(rng.uniform(1 - jitter, 1 + jitter))
    return img, mask


class SegDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str, train: bool, crop: int = 512,
                 fraction: float = 1.0, limit: int = 0, seed: int = 42):
        data_dir = Path(data_dir)
        img_dir = data_dir / "yolo" / split / "images"
        mask_dir = data_dir / "masks" / split
        self.items = [(p, mask_dir / (p.stem + ".png")) for p in list_images(img_dir)]
        missing = [str(m) for _, m in self.items if not m.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} masks missing, e.g. {missing[0]}. Run prepare_data.py first.")
        if fraction < 1:
            self.items = sorted(random.Random(seed).sample(self.items, max(1, round(len(self.items) * fraction))))
        if limit:
            self.items = self.items[:limit]
        self.train, self.crop, self.seed = train, crop, seed
        self.epoch = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, mp = self.items[i]
        img = load_rgb(p)
        with Image.open(mp) as m:
            mask = m.convert("L").copy()
        if mask.size != img.size:
            raise ValueError(f"mask/image size mismatch for {p.name}: {mask.size} vs {img.size}")
        if self.train:
            # deterministic per (seed, epoch, index), independent of worker scheduling
            rng = random.Random(hash((self.seed, self.epoch, i)) & 0xFFFFFFFF)
            img, mask = augment(img, mask, self.crop, rng)
            return to_tensor(img), torch.from_numpy(np.array(mask, np.int64))
        return to_tensor(img), torch.from_numpy(np.array(mask, np.int64)), p.name
