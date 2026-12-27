"""Run a trained model on new fabric photos (one image or a folder).

    python src/predict.py --weights weights/best.pt --source path/to/image_or_folder

Saves annotated images and detections.csv to --out.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_images, load_rgb  # noqa: E402
from inference import draw, load_model, predict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "runs" / "predict"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    src = Path(a.source)
    files = list_images(src) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.weights)
    rows = []
    for f in files:
        img = load_rgb(f)
        dets = predict(model, img, conf=a.conf, imgsz=a.imgsz, device=a.device)
        draw(img, dets).save(out / f"{f.stem}_pred.jpg", quality=92)
        for d in dets:
            rows.append({"image": f.name, "class": d["class"], "confidence": round(d["conf"], 4),
                         "area_px": d["area_px"], "area_pct": round(d["area_pct"], 4),
                         "box_xyxy": " ".join(f"{v:.1f}" for v in d["box"])})
        verdict = "no defects" if not dets else ", ".join(
            f"{sum(d['class'] == c for d in dets)} {c}" for c in sorted({d['class'] for d in dets}))
        print(f"{f.name}: {verdict}")
    with open(out / "detections.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "class", "confidence", "area_px", "area_pct", "box_xyxy"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(files)} images -> {out}")


if __name__ == "__main__":
    main()
