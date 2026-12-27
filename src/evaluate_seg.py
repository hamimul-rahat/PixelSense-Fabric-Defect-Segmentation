"""Evaluate a trained U-Net / DeepLabV3+ on the test split with the SAME metrics code as YOLO.

Pixel metrics (IoU, Dice per class) use the arg-max prediction at native resolution.
Image-level metrics need a rule for "the model found a defect": a class counts as present when it
covers more than MIN_PIXELS pixels. MIN_PIXELS is chosen on the VALIDATION split (best balanced
accuracy of defective vs defect-free), never on the test split.

Produces (in --out): metrics.json, per_class.csv, pixel_confusion_matrix.png, examples/

    python src/evaluate_seg.py --weights runs/seg/unet_resnet34_512/weights/best.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_images, load_rgb, overlay_semantic  # noqa: E402
from evaluate_yolo import side_by_side  # noqa: E402
from metrics import K, SegEvaluator, print_summary, save_report  # noqa: E402
from seg_models import ARCH_LABEL, count_params, load_checkpoint, predict_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [0, 5, 10, 20, 35, 50, 100, 200, 500]


def run_split(model, data: Path, split: str, limit: int = 0):
    """Yield (path, image, gt mask, predicted mask, seconds) for every image of a split."""
    imgs = list_images(data / "yolo" / split / "images")
    if limit:
        imgs = imgs[:limit]
    dev = next(model.parameters()).device
    for p in imgs:
        img = load_rgb(p)
        gt = np.asarray(Image.open(data / "masks" / split / (p.stem + ".png")))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        pred = predict_mask(model, img)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        yield p, img, gt, pred, time.perf_counter() - t


def class_counts(mask: np.ndarray) -> np.ndarray:
    return np.bincount(mask.ravel(), minlength=K)


def tune_min_pixels(model, data: Path, split: str, limit: int = 0):
    rows = [(bool((gt > 0).any()), class_counts(pred)) for _, _, gt, pred, _ in run_split(model, data, split, limit)]
    table = []
    for mp in CANDIDATES:
        g = np.array([r[0] for r in rows])
        p = np.array([(r[1][1:] > mp).any() for r in rows])
        rec = (g & p).sum() / max(g.sum(), 1)
        spec = (~g & ~p).sum() / max((~g).sum(), 1)
        table.append({"min_pixels": mp, "defect_recall": float(rec), "specificity": float(spec),
                      "balanced_accuracy": float((rec + spec) / 2)})
    best = max(table, key=lambda r: (round(r["balanced_accuracy"], 6), -r["min_pixels"]))
    return best["min_pixels"], table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--min-pixels", default="auto", help="'auto' (tuned on validation) or a number")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--examples", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images (quick tests)")
    a = ap.parse_args()

    data = Path(a.data).resolve()
    run_name = Path(a.weights).resolve().parents[1].name
    out = (Path(a.out) if a.out else ROOT / "reports" / "seg_eval" / run_name).resolve()
    model, ckpt = load_checkpoint(a.weights, a.device)
    label = ARCH_LABEL.get(ckpt["arch"], ckpt["arch"])

    if str(a.min_pixels) == "auto":
        min_px, tuning = tune_min_pixels(model, data, "valid", a.limit)
        print(f"min_pixels tuned on validation: {min_px} "
              f"(balanced accuracy {max(t['balanced_accuracy'] for t in tuning):.3f})")
    else:
        min_px, tuning = int(a.min_pixels), None

    ev = SegEvaluator(min_pixels=min_px)
    ex_dir = out / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    imgs = list_images(data / "yolo" / a.split / "images")[: a.limit or None]
    has_def = [bool(np.asarray(Image.open(data / "masks" / a.split / (p.stem + ".png"))).any()) for p in imgs]
    rng = np.random.default_rng(0)  # same picks as evaluate_yolo.py for the same split
    pos = [i for i, h in enumerate(has_def) if h]
    neg = [i for i, h in enumerate(has_def) if not h]
    n_pos = min(len(pos), int(a.examples * 0.75))
    pick = set(rng.choice(pos, n_pos, replace=False).tolist() if pos else []) | set(
        rng.choice(neg, min(len(neg), a.examples - n_pos), replace=False).tolist() if neg else [])
    times = []
    for i, (p, img, gt, pred, sec) in enumerate(run_split(model, data, a.split, a.limit)):
        cnt = class_counts(pred)
        ev.update(gt, pred, pred_present={k for k in range(1, K) if cnt[k] > min_px})
        times.append(sec)
        if i in pick:
            side_by_side(img, gt, overlay_semantic(img, pred, alpha=0.5)).save(ex_dir / f"{p.stem[:40]}.jpg",
                                                                             quality=90)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(imgs)} images")
    res = ev.compute()
    warm = times[3:] if len(times) > 6 else times  # skip warm-up
    extra = {"model": label, "arch": ckpt["arch"], "encoder": ckpt["encoder"], "weights": str(a.weights),
             "run": run_name, "split": a.split, "best_epoch": ckpt.get("best_epoch"),
             "params_millions": round(count_params(model), 2), "min_pixels": min_px, "min_pixels_tuning": tuning,
             "inference_ms_per_image": round(1000 * float(np.mean(warm)), 1),
             "device": str(next(model.parameters()).device)}
    save_report(res, out, label, extra)
    print(f"\n{label} ({ckpt['encoder']}) on {a.split}: mIoU {res['pixel']['mIoU_defects']:.3f}, "
          f"mDice {res['pixel']['mDice_defects']:.3f}, {extra['inference_ms_per_image']} ms/image")
    print_summary(res)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
