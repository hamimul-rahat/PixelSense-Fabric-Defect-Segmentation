"""Model building, checkpoints and full-image prediction for the semantic-segmentation models."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import NUM_CLASSES, upright
from seg_data import PAD_RGB, to_tensor

ARCHS = {"unet": "Unet", "deeplabv3plus": "DeepLabV3Plus", "unetplusplus": "UnetPlusPlus", "fpn": "FPN"}
ARCH_LABEL = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "unetplusplus": "U-Net++", "fpn": "FPN"}


def build_model(arch: str, encoder: str = "resnet34", encoder_weights: str | None = "imagenet"):
    import segmentation_models_pytorch as smp
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {list(ARCHS)}")
    return getattr(smp, ARCHS[arch])(encoder_name=encoder, encoder_weights=encoder_weights,
                                     in_channels=3, classes=NUM_CLASSES + 1)


def count_params(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def pick_device(device: str | None = None) -> torch.device:
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).isdigit():
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def load_checkpoint(path: str | Path, device=None):
    """Load a model saved by train_seg.py. Returns (model in eval mode, checkpoint dict)."""
    device = pick_device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["arch"], ckpt["encoder"], encoder_weights=None)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_logits(model, x: torch.Tensor) -> torch.Tensor:
    """x: 1x3xHxW normalised tensor -> 1xKxHxW logits; pads to a multiple of 32 and crops back."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    if ph or pw:
        pad_val = 0.0  # mean colour is 0 after normalisation
        x = F.pad(x, (0, pw, 0, ph), value=pad_val)
    return model(x)[..., :H, :W]


@torch.no_grad()
def predict_mask(model, img: Image.Image, device=None) -> np.ndarray:
    """PIL image -> HxW uint8 semantic mask (0 = background, k+1 = class k), at native resolution."""
    dev = next(model.parameters()).device if device is None else pick_device(device)
    x = to_tensor(upright(img)).unsqueeze(0).to(dev)
    return predict_logits(model, x).argmax(1)[0].byte().cpu().numpy()


__all__ = ["ARCHS", "ARCH_LABEL", "build_model", "count_params", "load_checkpoint", "pick_device",
           "predict_logits", "predict_mask", "PAD_RGB"]
