"""Evaluate a trained YOLOv11-seg model on the test split.

Produces (in --out):
  ultralytics_val/       standard YOLO plots (PR curves, confusion matrix) + mask/box mAP
  metrics.json           mAP + pixel IoU/Dice + image-level defect detection + class presence
  per_class.csv          per-class IoU, Dice, presence precision/recall
  map_per_class.csv      per-class mask/box precision, recall, AP50, AP50-95
  pixel_confusion_matrix.png
  examples/              ground truth vs prediction side by side

    python src/evaluate_yolo.py --weights runs/yolo/yolo11s-seg_640/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASS_NAMES, get_font, list_images, load_rgb, objs_to_semantic_mask,  # noqa: E402
                    overlay_semantic, read_label)
from inference import draw, load_model, predict, semantic_from_dets  # noqa: E402
from metrics import SegEvaluator, print_summary, save_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def split_dirs(data_yaml: Path, split: str):
    cfg = yaml.safe_load(open(data_yaml))
    base = Path(cfg["path"])
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    img_dir = base / cfg[split]
    lbl_dir = img_dir.parent / "labels"
    mask_dir = data_yaml.parent / "masks" / img_dir.parent.name
    return img_dir, lbl_dir, mask_dir


def gt_mask(img_path: Path, lbl_dir: Path, mask_dir: Path, size) -> np.ndarray:
    p = mask_dir / (img_path.stem + ".png")
    if p.exists():
        return np.asarray(Image.open(p))
    return objs_to_semantic_mask(read_label(lbl_dir / (img_path.stem + ".txt")), *size)


def side_by_side(img, gt, pred_img, title_left="Ground truth", title_right="Prediction"):
    left = overlay_semantic(img, gt, alpha=0.5)
    W, H = img.size
    bar = max(28, H // 18)
    sheet = Image.new("RGB", (2 * W + 10, H + bar), "white")
    sheet.paste(left, (0, bar))
    sheet.paste(pred_img, (W + 10, bar))
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    f = get_font(int(bar * 0.6))
    d.text((6, bar // 2), title_left, fill="#191919", font=f, anchor="lm")
    d.text((W + 16, bar // 2), title_right, fill="#191919", font=f, anchor="lm")
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "data.yaml"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold for pixel/image metrics")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--examples", type=int, default=16, help="number of GT-vs-prediction images to save")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only first N images (quick tests)")
    a = ap.parse_args()

    data = Path(a.data).resolve()
    out = (Path(a.out) if a.out else ROOT / "reports" / "yolo_eval" / Path(a.weights).parents[1].name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.weights)

    # ---- 1. standard YOLO metrics (mAP over all confidence thresholds)
    m = model.val(data=str(data), split=a.split, imgsz=a.imgsz, device=a.device, plots=True,
                  project=str(out), name="ultralytics_val", exist_ok=True, verbose=False)
    yolo = {"mask_mAP50": float(m.seg.map50), "mask_mAP50_95": float(m.seg.map),
            "box_mAP50": float(m.box.map50), "box_mAP50_95": float(m.box.map),
            "speed_ms_per_image": {k: round(float(v), 2) for k, v in m.speed.items()}, "per_class": {}}
    rows = ["class,mask_P,mask_R,mask_AP50,mask_AP50_95,box_AP50,box_AP50_95"]
    for i, c in enumerate(m.seg.ap_class_index):
        p, r, ap50, ap = m.seg.class_result(i)
        bp, br, bap50, bap = m.box.class_result(i)
        yolo["per_class"][CLASS_NAMES[int(c)]] = {"mask_P": p, "mask_R": r, "mask_AP50": ap50, "mask_AP50_95": ap,
                                                  "box_AP50": bap50, "box_AP50_95": bap}
        rows.append(f"{CLASS_NAMES[int(c)]},{p:.4f},{r:.4f},{ap50:.4f},{ap:.4f},{bap50:.4f},{bap:.4f}")
    (out / "map_per_class.csv").write_text("\n".join(rows) + "\n")

    # ---- 2. pixel / image metrics at a fixed confidence threshold
    img_dir, lbl_dir, mask_dir = split_dirs(data, a.split)
    imgs = list_images(img_dir)
    if a.limit:
        imgs = imgs[: a.limit]
    ev = SegEvaluator()
    ex_dir = out / "examples"
    ex_dir.mkdir(exist_ok=True)
    # pick examples: spread over defective and defect-free images
    has_def = [bool(read_label(lbl_dir / (p.stem + ".txt"))) for p in imgs]
    rng = np.random.default_rng(0)
    pos = [i for i, h in enumerate(has_def) if h]
    neg = [i for i, h in enumerate(has_def) if not h]
    n_pos = min(len(pos), int(a.examples * 0.75))
    pick = set(rng.choice(pos, n_pos, replace=False).tolist() if pos else []) | set(
        rng.choice(neg, min(len(neg), a.examples - n_pos), replace=False).tolist() if neg else [])
    times = []
    cuda = torch.cuda.is_available() and str(a.device) != "cpu"
    for i, p in enumerate(imgs):
        img = load_rgb(p)
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        dets = predict(model, img, conf=a.conf, imgsz=a.imgsz, device=a.device)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        pred = semantic_from_dets(dets, *img.size)
        gt = gt_mask(p, lbl_dir, mask_dir, img.size)
        ev.update(gt, pred, pred_present={d["class_id"] + 1 for d in dets})
        if i in pick:
            side_by_side(img, gt, draw(img, dets)).save(ex_dir / f"{p.stem[:40]}.jpg", quality=90)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(imgs)} images")
    res = ev.compute()
    warm = times[3:] if len(times) > 6 else times  # skip warm-up
    extra = {"model": "YOLOv11-seg", "weights": str(a.weights), "run": out.name, "split": a.split,
             "imgsz": a.imgsz, "conf_threshold": a.conf, "yolo_metrics": yolo,
             "params_millions": round(sum(q.numel() for q in model.model.parameters()) / 1e6, 2),
             # same timing rule as evaluate_seg.py: one image in -> masks out, warm-up skipped
             "inference_ms_per_image": round(1000 * float(np.mean(warm)), 1) if warm else None}
    save_report(res, out, "YOLOv11-seg", extra)

    print(f"\nMask mAP50 {yolo['mask_mAP50']:.3f} | mask mAP50-95 {yolo['mask_mAP50_95']:.3f} | "
          f"box mAP50 {yolo['box_mAP50']:.3f}")
    print_summary(res)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
