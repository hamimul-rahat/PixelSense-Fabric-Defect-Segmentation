"""Model-agnostic segmentation metrics, shared by YOLOv11-seg and U-Net so results are comparable.

Pixel level   : confusion matrix over {background + 4 classes} accumulated over the whole split,
                then IoU, Dice (F1) per class, mean IoU / Dice over the 4 defect classes, pixel accuracy.
Image level   : "is this fabric defective?" (any defect pixel / instance) -> accuracy, precision,
                recall (defect detection rate), specificity, false-alarm rate on defect-free images.
Class presence: per class, "does the image contain this defect?" -> precision / recall / F1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import CLASS_NAMES, SEM_NAMES

K = len(SEM_NAMES)  # 5 = background + 4 classes


class SegEvaluator:
    def __init__(self, min_pixels: int = 0):
        self.cm = np.zeros((K, K), dtype=np.int64)  # rows = ground truth, cols = prediction
        self.min_pixels = min_pixels  # predicted area needed to call a class "present" (semantic models)
        self.img = []  # (gt_classes:set, pred_classes:set)

    def update(self, gt: np.ndarray, pred: np.ndarray, pred_present: set[int] | None = None) -> None:
        """gt, pred: HxW int masks with values 0..4. pred_present: class ids (1..4) predicted present;
        if None it is derived from pred pixels (> min_pixels)."""
        assert gt.shape == pred.shape, (gt.shape, pred.shape)
        self.cm += np.bincount(K * gt.astype(np.int64).ravel() + pred.astype(np.int64).ravel(),
                               minlength=K * K).reshape(K, K)
        gt_set = {int(k) for k in np.unique(gt) if k > 0}
        if pred_present is None:
            vals, cnt = np.unique(pred, return_counts=True)
            pred_present = {int(v) for v, c in zip(vals, cnt) if v > 0 and c > self.min_pixels}
        self.img.append((gt_set, set(pred_present)))

    def compute(self) -> dict:
        cm = self.cm.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / np.maximum(tp + fn, 1)
        pixel = {
            "per_class": {SEM_NAMES[k]: {"IoU": iou[k], "Dice": dice[k], "precision": prec[k], "recall": rec[k],
                                         "gt_pixels": int(cm[k].sum())} for k in range(K)},
            "mIoU_defects": float(iou[1:].mean()), "mDice_defects": float(dice[1:].mean()),
            "mIoU_all": float(iou.mean()), "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "defect_vs_background_IoU": self._binary_iou(),
        }
        # image level: defective or not
        g = np.array([len(a) > 0 for a, _ in self.img])
        p = np.array([len(b) > 0 for _, b in self.img])
        TP, TN = int((g & p).sum()), int((~g & ~p).sum())
        FP, FN = int((~g & p).sum()), int((g & ~p).sum())
        image = {"n_images": len(g), "n_defective": int(g.sum()), "n_defect_free": int((~g).sum()),
                 "TP": TP, "TN": TN, "FP": FP, "FN": FN,
                 "accuracy": (TP + TN) / max(len(g), 1), "precision": TP / max(TP + FP, 1),
                 "recall_defect_detection": TP / max(TP + FN, 1), "specificity": TN / max(TN + FP, 1),
                 "false_alarm_rate_on_defect_free": FP / max(TN + FP, 1)}
        image["f1"] = 2 * image["precision"] * image["recall_defect_detection"] / max(
            image["precision"] + image["recall_defect_detection"], 1e-9)
        # class presence (multi-label)
        pres = {}
        for k in range(1, K):
            gk = np.array([k in a for a, _ in self.img])
            pk = np.array([k in b for _, b in self.img])
            tp_, fp_, fn_ = int((gk & pk).sum()), int((~gk & pk).sum()), int((gk & ~pk).sum())
            pr, rc = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
            pres[SEM_NAMES[k]] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9),
                                  "support": int(gk.sum())}
        return _floatify({"pixel": pixel, "image": image, "class_presence": pres,
                          "pixel_confusion_matrix": self.cm.tolist(), "labels": SEM_NAMES})

    def _binary_iou(self) -> float:
        cm = self.cm
        tp = cm[1:, 1:].sum()
        fp = cm[0, 1:].sum()
        fn = cm[1:, 0].sum()
        return float(tp / max(tp + fp + fn, 1))


def _floatify(o):
    if isinstance(o, dict):
        return {k: _floatify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_floatify(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def save_report(res: dict, out: Path, title: str, extra: dict | None = None) -> None:
    """Write metrics.json, per_class.csv and confusion-matrix figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    if extra:
        res = {**extra, **res}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    lines = ["class,IoU,Dice,pixel_precision,pixel_recall,presence_precision,presence_recall,presence_f1"]
    for n in CLASS_NAMES:
        p, c = res["pixel"]["per_class"][n], res["class_presence"][n]
        lines.append(f"{n},{p['IoU']:.4f},{p['Dice']:.4f},{p['precision']:.4f},{p['recall']:.4f},"
                     f"{c['precision']:.4f},{c['recall']:.4f},{c['f1']:.4f}")
    (out / "per_class.csv").write_text("\n".join(lines) + "\n")

    cm = np.array(res["pixel_confusion_matrix"], dtype=np.float64)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K), SEM_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(K), SEM_NAMES)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.55 else "#191919")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"{title}: pixel confusion (row-normalised)", fontsize=10, loc="left")
    fig.colorbar(im, fraction=0.046, pad=0.04).outline.set_visible(False)
    fig.savefig(out / "pixel_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def print_summary(res: dict) -> None:
    px, im = res["pixel"], res["image"]
    print(f"\n{'Class':<14}{'IoU':>8}{'Dice':>8}{'Pres.P':>8}{'Pres.R':>8}")
    for n in CLASS_NAMES:
        p, c = px["per_class"][n], res["class_presence"][n]
        print(f"{n:<14}{p['IoU']:>8.3f}{p['Dice']:>8.3f}{c['precision']:>8.3f}{c['recall']:>8.3f}")
    print(f"{'mean (defects)':<14}{px['mIoU_defects']:>8.3f}{px['mDice_defects']:>8.3f}")
    print(f"Image level: accuracy {im['accuracy']:.3f} | defect recall {im['recall_defect_detection']:.3f} | "
          f"false alarms on defect-free {im['false_alarm_rate_on_defect_free']:.3f}")
