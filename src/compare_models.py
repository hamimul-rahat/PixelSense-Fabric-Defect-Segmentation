"""Compare every evaluated model (YOLOv11-seg, U-Net, DeepLabV3+) on the same test split.

Reads reports/yolo_eval/*/metrics.json and reports/seg_eval/*/metrics.json (written by
evaluate_yolo.py and evaluate_seg.py, which share the same metrics code) and writes:
  comparison.csv / comparison.md   one row per run: IoU and Dice per class, image-level results, speed, size
  comparison_iou.png               per-class IoU of the charted runs
  accuracy_vs_speed.png            mean IoU against inference time

    python src/compare_models.py --reports reports
    python src/compare_models.py --reports reports --runs yolo11s-seg_640 unet_resnet34_512 deeplabv3plus_resnet34_512
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Colour follows the model family, never its position (validated categorical slots, distinct from the class colours)
FAMILY_COLOR = {"YOLOv11-seg": "#6a4ce2", "U-Net": "#e24d8b", "DeepLabV3+": "#008a17"}
OTHER_COLOR = "#257de0"
FAMILY_ORDER = ["YOLOv11-seg", "U-Net", "DeepLabV3+"]


def color_of(r):
    return FAMILY_COLOR.get(r["model"], OTHER_COLOR)


def order_key(r):
    return (FAMILY_ORDER.index(r["model"]) if r["model"] in FAMILY_ORDER else len(FAMILY_ORDER), r["run"])
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(reports: Path) -> list[dict]:
    rows = []
    for kind in ("yolo_eval", "seg_eval"):
        for p in sorted((reports / kind).glob("*/metrics.json")):
            m = json.loads(p.read_text())
            if m.get("split", "test") != "test":
                continue
            px, im = m["pixel"], m["image"]
            ms = m.get("inference_ms_per_image")
            old_timing = ms is None and "inference_ms_per_image_end_to_end" in m
            r = {"run": p.parent.name, "model": m.get("model", kind),
                 "params_M": m.get("params_millions"),
                 "mIoU": px["mIoU_defects"], "mDice": px["mDice_defects"],
                 **{f"IoU {c}": px["per_class"][c]["IoU"] for c in CLASS_NAMES},
                 **{f"Dice {c}": px["per_class"][c]["Dice"] for c in CLASS_NAMES},
                 "image accuracy": im["accuracy"], "defect recall": im["recall_defect_detection"],
                 "false alarm rate": im["false_alarm_rate_on_defect_free"],
                 "ms/image": ms if ms is not None else m.get("inference_ms_per_image_end_to_end"),
                 "timing": "end-to-end (re-run evaluate_yolo.py)" if old_timing else "model only",
                 "mask mAP50": m.get("yolo_metrics", {}).get("mask_mAP50"),
                 "n_test_images": im["n_images"]}
            rows.append(r)
    return rows


def pick_charted(rows, wanted):
    if wanted:
        out = [r for w in wanted for r in rows if r["run"] == w]
        missing = set(wanted) - {r["run"] for r in out}
        if missing:
            print("Not found (skipped):", ", ".join(sorted(missing)))
        return sorted(out, key=order_key)[:4]
    out, seen = [], set()
    yolo = [r for r in rows if r["model"].startswith("YOLO")]
    main = [r for r in yolo if r["run"] == "yolo11s-seg_640"] or yolo[:1]
    for r in main + sorted((r for r in rows if not r["model"].startswith("YOLO")), key=order_key):
        if r["model"] not in seen:
            out.append(r)
            seen.add(r["model"])
    return sorted(out, key=order_key)[:4]


def style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False})


def chart_iou(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    style(plt)
    groups = CLASS_NAMES + ["Mean (4 defects)"]
    n = len(runs)
    w = 0.8 / max(n, 1)
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    for i, r in enumerate(runs):
        vals = [r[f"IoU {c}"] for c in CLASS_NAMES] + [r["mIoU"]]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, width=w, color=color_of(r), edgecolor="white",
                      linewidth=2, label=f"{r['model']} ({r['run']})")
        b = bars[-1]  # label only the mean group
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, [g.replace(" (", "\n(") for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.axvline(len(groups) - 1.5, color="#bdbdbd", lw=0.8, ls=(0, (3, 3)))
    ax.set_ylabel("IoU on the test set (higher is better)")
    ax.set_ylim(0, min(1.0, max(0.05, ax.get_ylim()[1] * 1.12)))
    ax.set_title("Pixel IoU per defect class", loc="left", fontweight="bold", color=TEXT)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=min(n, 2), fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def chart_speed(rows, charted, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    pts = [r for r in rows if r["ms/image"]]
    if not pts:
        return
    charted_runs = {r["run"] for r in charted}
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for r in sorted(pts, key=order_key):
        c = color_of(r) if r["run"] in charted_runs else "#9c9c9c"
        ax.scatter(r["ms/image"], r["mIoU"], s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(r["run"], (r["ms/image"], r["mIoU"]), xytext=(7, 4), textcoords="offset points",
                    fontsize=8.5, color=TEXT)
    ax.set_xlabel("Inference time per image (ms, lower is better)")
    ax.set_ylabel("Mean IoU, 4 defect classes")
    ax.set_title("Accuracy vs speed", loc="left", fontweight="bold", color=TEXT)
    ax.margins(x=0.25, y=0.2)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--out", default=None, help="default: <reports>/comparison")
    ap.add_argument("--runs", nargs="*", help="runs to chart (max 4); the table always lists every run")
    a = ap.parse_args()
    reports = Path(a.reports)
    out = Path(a.out) if a.out else reports / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_runs(reports)
    if not rows:
        sys.exit(f"No test-set metrics.json found under {reports}/yolo_eval or {reports}/seg_eval")
    sizes = {r["n_test_images"] for r in rows}
    if len(sizes) > 1:
        print(f"WARNING: runs were evaluated on different numbers of test images {sorted(sizes)}; "
              "compare only runs evaluated on the full test set.")
    with open(out / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    f3 = lambda v: "–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    cols = ["model", "run", "params_M", "mIoU", "mDice"] + [f"IoU {c}" for c in CLASS_NAMES] + \
           ["defect recall", "false alarm rate", "ms/image"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: -r["mIoU"]):
        md.append("| " + " | ".join(f3(r[c]) if c not in ("params_M", "ms/image") or r[c] is None
                                    else f"{r[c]:.1f}" for c in cols) + " |")
    (out / "comparison.md").write_text("\n".join(md) + "\n")
    charted = pick_charted(rows, a.runs)
    chart_iou(charted, out / "comparison_iou.png")
    chart_speed(rows, charted, out / "accuracy_vs_speed.png")
    print("\n".join(md))
    if any(r["timing"] != "model only" for r in rows):
        print("\nNote: some YOLO runs were evaluated with the older script (timing includes file loading); "
              "re-run evaluate_yolo.py on them for a fair speed comparison.")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
