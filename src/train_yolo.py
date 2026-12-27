"""Train YOLOv11 instance segmentation on the prepared fabric-defect dataset.

    python src/train_yolo.py --model yolo11s-seg.pt --epochs 100 --imgsz 640 --batch 16

Recommended thesis experiments (change one thing at a time):
    E1 baseline     --model yolo11n-seg.pt
    E2 bigger model --model yolo11s-seg.pt   (or m)
    E3 small defects --imgsz 1024            (needle marks are ~30 px; upscaling helps tiny objects)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "data.yaml"))
    ap.add_argument("--model", default="yolo11s-seg.pt", help="yolo11{n,s,m,l,x}-seg.pt (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto-fit GPU memory")
    ap.add_argument("--patience", type=int, default=30, help="early stopping (epochs without val improvement)")
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--project", default=str(ROOT / "runs" / "yolo"))
    ap.add_argument("--name", default=None, help="run name (default: <model>_<imgsz>)")
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu' for CPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of TRAIN set (quick tests only)")
    ap.add_argument("--cache", default=False, help="'ram' or 'disk' to speed up epochs")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO

    # resuming: --model <run>/weights/last.pt  -> keep the original run name
    name = a.name or (Path(a.model).parents[1].name if a.resume else f"{Path(a.model).stem}_{a.imgsz}")
    model = YOLO(a.model)
    t0 = time.time()
    if a.resume:  # every setting (epochs, batch, imgsz, augmentation ...) comes from the checkpoint
        model.train(resume=True, device=a.device, workers=a.workers)
    else:
        model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience,
            optimizer=a.optimizer, lr0=a.lr0, project=str(Path(a.project).resolve()), name=name, exist_ok=True,
            device=a.device, workers=a.workers, seed=a.seed, deterministic=True, fraction=a.fraction,
            cache=a.cache, plots=True,
            # Augmentation tuned for fabric: texture has no "up", so vertical flips are safe.
            fliplr=0.5, flipud=0.5, degrees=0.0, mosaic=1.0, close_mosaic=10,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, scale=0.5, translate=0.1,
        )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    targs = model.trainer.args  # the real settings (on --resume they come from the checkpoint)
    imgsz = int(targs.imgsz)
    summary = {"model": str(targs.model), "imgsz": imgsz, "epochs_requested": int(targs.epochs),
               "batch": int(targs.batch),
               "train_minutes": round((time.time() - t0) / 60, 1), "best_weights": str(best)}
    # validate best weights on the validation split for a clean summary
    m = YOLO(str(best)).val(data=a.data, split="val", imgsz=imgsz, device=a.device, plots=False,
                            project=str(Path(a.project).resolve()), name=name + "_val", exist_ok=True, verbose=False)
    summary.update({"val_mask_mAP50": float(m.seg.map50), "val_mask_mAP50_95": float(m.seg.map),
                    "val_box_mAP50": float(m.box.map50), "val_box_mAP50_95": float(m.box.map)})
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
