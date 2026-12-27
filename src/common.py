"""Shared helpers: class names, colors, YOLO-seg label I/O, mask rasterisation, overlays."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Class order matches the Roboflow export (index = YOLO class id).
CLASS_NAMES = ["Needle Mark", "Hole", "Missing Yarn", "Stain"]
NUM_CLASSES = len(CLASS_NAMES)

# Semantic mask values: 0 = background, 1..4 = CLASS_NAMES[i-1]
SEM_NAMES = ["Background"] + CLASS_NAMES

# Fixed categorical colors (one per class, same everywhere: charts, overlays, app).
CLASS_COLORS_HEX = ["#257de0", "#f47230", "#00b894", "#f2a600"]
DEFECT_FREE_HEX = "#8c8c8c"
CLASS_COLORS_RGB = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in CLASS_COLORS_HEX]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Roboflow names look like  IMG_20260506_021313_jpg.rf.<hash>.jpg
# The 5 class folders use    IMG_20260506_021313_jpg.rf.<id>_result.jpg  or  IMG_20260506_021313_result.jpg
_KEY_RE = re.compile(r"(_jpe?g|_JPE?G|_png|_PNG)?\.rf\..*$|_result\.[A-Za-z]+$|\.[A-Za-z]+$")


def photo_key(filename: str) -> str:
    """Return the source-photo id shared by all copies (augmentations) of one photo."""
    return _KEY_RE.sub("", Path(filename).name)


def read_label(path: str | Path) -> list[tuple[int, np.ndarray]]:
    """Read a YOLO-seg label file -> list of (class_id, Nx2 array of normalised xy).

    Bounding-box lines (class cx cy w h) are converted to 4-corner polygons.
    Lines with fewer than 3 points are skipped. Coordinates are clipped to [0, 1].
    """
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        c = int(float(t[0]))
        v = np.asarray(t[1:], dtype=np.float64)
        if len(v) == 4:  # bbox -> polygon
            cx, cy, w, h = v
            pts = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                            [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
        else:
            if len(v) % 2:
                v = v[:-1]
            pts = v.reshape(-1, 2)
        if len(pts) < 3:
            continue
        out.append((c, np.clip(pts, 0.0, 1.0)))
    return out


def write_label(path: str | Path, objs: list[tuple[int, np.ndarray]]) -> None:
    # repr() keeps full float precision, so re-reading gives exactly the same polygon
    # (and the PNG masks drawn from it match the labels pixel for pixel).
    lines = [f"{c} " + " ".join(f"{float(x)!r} {float(y)!r}" for x, y in pts) for c, pts in objs]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def polygon_area(pts: np.ndarray) -> float:
    """Shoelace area of a polygon (same units as pts)."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def objs_to_semantic_mask(objs, width: int, height: int) -> np.ndarray:
    """Rasterise polygons into an HxW uint8 mask (0 = background, k+1 = class k).

    Larger polygons are drawn first so small defects lying on top of large ones survive.
    """
    m = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(m)
    for c, pts in sorted(objs, key=lambda o: -polygon_area(o[1])):
        xy = [(float(x * width), float(y * height)) for x, y in pts]
        d.polygon(xy, fill=int(c) + 1, outline=int(c) + 1)
    return np.asarray(m)


def overlay_semantic(img: Image.Image, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a semantic mask onto an image, with class colors and a solid edge."""
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    out = base.copy()
    for k, rgb in enumerate(CLASS_COLORS_RGB, start=1):
        sel = mask == k
        if sel.any():
            out[sel] = (1 - alpha) * base[sel] + alpha * np.array(rgb, np.float32)
            # edge: pixels of the class that touch another value
            edge = sel & ~(np.roll(sel, 1, 0) & np.roll(sel, -1, 0) & np.roll(sel, 1, 1) & np.roll(sel, -1, 1))
            out[edge] = rgb
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def get_font(size: int = 16):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def upright(img: Image.Image) -> Image.Image:
    """Apply the EXIF rotation tag (phone photos) and return an RGB image without the tag."""
    return ImageOps.exif_transpose(img).convert("RGB")


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return upright(im)


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)
