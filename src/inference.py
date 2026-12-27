"""YOLOv11-seg inference helpers shared by evaluate_yolo.py, predict.py and the Gradio app."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import CLASS_COLORS_RGB, CLASS_NAMES, get_font, overlay_semantic, upright


def load_model(weights: str | Path):
    from ultralytics import YOLO
    return YOLO(str(weights))


def predict(model, img: Image.Image, conf: float = 0.25, imgsz: int = 640, device=None) -> list[dict]:
    """Run the model on one PIL image. Returns detections with full-resolution boolean masks.

    Pass the image through common.upright() first (load_rgb does this) and draw on that same
    image: masks are in the coordinates of the upright image.
    """
    img = upright(img)
    r = model.predict(img, conf=conf, imgsz=imgsz, retina_masks=True, device=device, verbose=False)[0]
    dets = []
    if r.masks is None or len(r.boxes) == 0:
        return dets
    masks = r.masks.data.cpu().numpy() > 0.5
    W, H = img.size
    for m, c, s, b in zip(masks, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
        if m.shape != (H, W):  # safety: resize if ultralytics returned a different size
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        dets.append({"class_id": int(c), "class": CLASS_NAMES[int(c)], "conf": float(s), "mask": m,
                     "box": [float(v) for v in b], "area_px": int(m.sum()),
                     "area_pct": float(100 * m.sum() / (W * H))})
    return dets


def semantic_from_dets(dets: list[dict], width: int, height: int) -> np.ndarray:
    """Instance masks -> HxW semantic mask (0 = background); higher-confidence instances win overlaps."""
    sem = np.zeros((height, width), dtype=np.uint8)
    for d in sorted(dets, key=lambda d: d["conf"]):
        sem[d["mask"]] = d["class_id"] + 1
    return sem


def draw(img: Image.Image, dets: list[dict], alpha: float = 0.45, labels: bool = True) -> Image.Image:
    """Colored mask overlay + 'Class 0.87' tags."""
    img = img.convert("RGB")
    out = overlay_semantic(img, semantic_from_dets(dets, *img.size), alpha=alpha)
    if not labels or not dets:
        return out
    d = ImageDraw.Draw(out)
    font = get_font(max(12, int(min(img.size) / 40)))
    for det in sorted(dets, key=lambda d: d["conf"]):
        x1, y1, x2, y2 = det["box"]
        col = CLASS_COLORS_RGB[det["class_id"]]
        d.rectangle([x1, y1, x2, y2], outline=col, width=max(1, int(min(img.size) / 400)))
        tag = f"{det['class']} {det['conf']:.2f}"
        tb = d.textbbox((x1, y1), tag, font=font)
        ty = y1 - (tb[3] - tb[1]) - 4 if y1 - (tb[3] - tb[1]) - 4 > 0 else y2 + 2
        d.rectangle([x1, ty, x1 + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 4], fill=col)
        d.text((x1 + 3, ty + 1), tag, fill="white", font=font)
    return out
