"""Exploratory data analysis of the prepared dataset -> reports/figures/*.png + reports/eda_summary.md

Statistics use ONE copy per source photo (augmented copies would double-count defects).

    python src/eda.py --data data/processed
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASS_COLORS_HEX, CLASS_NAMES, DEFECT_FREE_HEX, get_font, load_rgb,  # noqa: E402
                    objs_to_semantic_mask, overlay_semantic, polygon_area, read_label)

ROOT = Path(__file__).resolve().parents[1]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def load(data: Path):
    rows = list(csv.DictReader(open(data / "manifest.csv")))
    seen, uniq = set(), []
    for r in rows:  # first copy of each photo
        if r["photo_key"] not in seen:
            seen.add(r["photo_key"])
            uniq.append(r)
    for r in uniq:
        r["objs"] = read_label(data / "yolo" / r["split"] / "labels" / (Path(r["image"]).stem + ".txt"))
        r["w"], r["h"] = int(r["width"]), int(r["height"])
    return rows, uniq


def bar_labels(ax, bars, fmt="{:,.0f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=TEXT)


def fig_class_counts(uniq, out):
    imgs = collections.Counter()
    inst = collections.Counter()
    for r in uniq:
        if not r["objs"]:
            imgs["Defect Free"] += 1
        for c in {c for c, _ in r["objs"]}:
            imgs[CLASS_NAMES[c]] += 1
        for c, _ in r["objs"]:
            inst[CLASS_NAMES[c]] += 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = ["Defect Free"] + CLASS_NAMES
    cols = [DEFECT_FREE_HEX] + CLASS_COLORS_HEX
    b = axes[0].bar(names, [imgs[n] for n in names], color=cols, width=0.6, edgecolor="white", linewidth=2)
    bar_labels(axes[0], b)
    axes[0].set_title("Photos containing each class")
    axes[0].set_ylabel("Photos")
    b = axes[1].bar(CLASS_NAMES, [inst[n] for n in CLASS_NAMES], color=CLASS_COLORS_HEX, width=0.6,
                    edgecolor="white", linewidth=2)
    bar_labels(axes[1], b)
    axes[1].set_title("Defect instances (masks) per class")
    axes[1].set_ylabel("Instances")
    for ax in axes:
        ax.set_xticks(ax.get_xticks(), [t.get_text().replace(" ", "\n") for t in ax.get_xticklabels()])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.savefig(out / "fig1_class_distribution.png")
    plt.close(fig)
    return imgs, inst


def fig_instances_per_image(uniq, out):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True)
    stats = {}
    for c, ax in enumerate(axes):
        n = [sum(1 for k, _ in r["objs"] if k == c) for r in uniq]
        n = [x for x in n if x > 0] or [0]
        stats[CLASS_NAMES[c]] = (np.mean(n), int(np.max(n)))
        bins = np.arange(1, 12)
        clipped = np.clip(n, 1, 10)
        cnt = [int(np.sum(clipped == b)) for b in bins[:-1]]
        ax.bar([str(b) if b < 10 else "10+" for b in bins[:-1]], cnt, color=CLASS_COLORS_HEX[c], width=0.75)
        ax.set_title(CLASS_NAMES[c])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0, labelsize=8)
        ax.set_xlabel("Instances per photo")
        ax.text(0.97, 0.95, f"mean {np.mean(n):.1f}\nmax {max(n)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=TEXT2)
    axes[0].set_ylabel("Photos")
    fig.suptitle("How many instances of a class appear in one photo", x=0.02, ha="left",
                 fontweight="bold", color=TEXT, y=1.04)
    fig.savefig(out / "fig2_instances_per_image.png")
    plt.close(fig)
    return stats


def fig_defect_size(uniq, out):
    areas = {c: [] for c in range(4)}
    for r in uniq:
        for c, pts in r["objs"]:
            areas[c].append(100 * polygon_area(pts))  # normalised coords -> % of image
    fig, ax = plt.subplots(figsize=(9, 3.4))
    data = [np.clip(areas[c], 1e-3, None) for c in range(4)][::-1]
    try:  # matplotlib >= 3.10
        orient = dict(orientation="horizontal")
        plt.figure().add_subplot().boxplot([[1]], **orient)
        plt.close()
    except TypeError:
        orient = dict(vert=False)
    bp = ax.boxplot(data, **orient, widths=0.5, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=2.5, alpha=0.35, markeredgewidth=0),
                    medianprops=dict(color=TEXT, linewidth=1.5), whiskerprops=dict(color="#9c9c9c"),
                    capprops=dict(color="#9c9c9c"))
    for patch, fl, c in zip(bp["boxes"], bp["fliers"], range(3, -1, -1)):
        patch.set_facecolor(CLASS_COLORS_HEX[c])
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
        fl.set_markerfacecolor(CLASS_COLORS_HEX[c])
    ax.set_yticks(range(1, 5), CLASS_NAMES[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("Defect area (% of image, log scale; values below 0.001% drawn at 0.001%)")
    ax.set_title("Defect size per class", loc="left")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    med = {CLASS_NAMES[c]: float(np.median(areas[c])) for c in range(4)}
    for i, c in enumerate(range(3, -1, -1), start=1):
        ax.annotate(f"median {med[CLASS_NAMES[c]]:.2f}%", (np.max(areas[c]), i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT2)
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
    fig.savefig(out / "fig3_defect_size.png")
    plt.close(fig)
    return med, {CLASS_NAMES[c]: float(np.mean(np.array(areas[c]) < 0.1) * 100) for c in range(4)}


def fig_location(uniq, out):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), gridspec_kw=dict(wspace=0.3))
    for c, ax in enumerate(axes):
        if c:
            ax.set_yticklabels([])
        xy = np.array([pts.mean(0) for r in uniq for k, pts in r["objs"] if k == c]).reshape(-1, 2)
        h, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=10, range=[[0, 1], [0, 1]])
        im = ax.imshow(h, cmap="Blues", extent=[0, 1, 1, 0], interpolation="nearest")
        ax.set_title(CLASS_NAMES[c])
        ax.grid(False)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
    axes[0].set_ylabel("y (top = 0)")
    fig.suptitle("Where defects sit in the image (instance centres, count per cell)", x=0.02, ha="left",
                 fontweight="bold", color=TEXT, y=1.02)
    fig.savefig(out / "fig4_defect_location.png")
    plt.close(fig)


def fig_samples(uniq, data, out, per_row=4, seed=0):
    rng = np.random.default_rng(seed)
    groups = [("Defect Free", [r for r in uniq if not r["objs"] and r["split"] == "train"])]
    for c, n in enumerate(CLASS_NAMES):
        groups.append((n, [r for r in uniq if r["split"] == "train" and r["objs"]
                           and collections.Counter(k for k, _ in r["objs"]).most_common(1)[0][0] == c]))
    tile, lab = 260, 190
    small = get_font(26)
    sheet = Image.new("RGB", (lab + per_row * (tile + 8), len(groups) * (tile + 8) + 8), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for gi, (name, rows) in enumerate(groups):
        y = 8 + gi * (tile + 8)
        col = DEFECT_FREE_HEX if gi == 0 else CLASS_COLORS_HEX[gi - 1]
        d.rectangle([8, y + tile // 2 - 13, 34, y + tile // 2 + 13], fill=col)
        d.multiline_text((44, y + tile // 2), name.replace(" ", "\n"), fill=TEXT, font=small, anchor="lm",
                         spacing=4)
        for j, idx in enumerate(rng.choice(len(rows), size=min(per_row, len(rows)), replace=False)):
            r = rows[idx]
            img = load_rgb(data / "yolo" / r["split"] / "images" / r["image"])
            m = objs_to_semantic_mask(r["objs"], *img.size)
            ov = overlay_semantic(img, m, alpha=0.5)
            ov.thumbnail((tile, tile))
            x = lab + j * (tile + 8)
            sheet.paste(ov, (x + (tile - ov.width) // 2, y + (tile - ov.height) // 2))
    sheet.save(out / "fig5_samples_with_masks.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    a = ap.parse_args()
    figs = a.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    rows, uniq = load(a.data)
    rep = json.load(open(a.data / "split_report.json"))

    imgs, inst = fig_class_counts(uniq, figs)
    ipi = fig_instances_per_image(uniq, figs)
    med, tiny = fig_defect_size(uniq, figs)
    fig_location(uniq, figs)
    fig_samples(uniq, a.data, figs)
    sizes = collections.Counter(f"{r['w']}x{r['h']}" for r in uniq).most_common(6)

    S = ["train", "valid", "test"]
    md = ["# Exploratory data analysis", "",
          f"Subset: **{rep['fraction']:.0%} of photos per class**, split {'/'.join(f'{x:.0%}' for x in rep['ratios'])} "
          f"by scene (seed {rep['seed']}): all copies and burst shots of one scene stay in one split. "
          f"Source: {rep['source_images']} images = {rep['source_photos']} photos = "
          f"{rep['notes'].get('scene_groups', '?')} scenes.",
          "Statistics below use one copy per photo.", "",
          "## Split composition (photos)", "",
          "| Class | " + " | ".join(S) + " | Total |", "|---|" + "---:|" * 4]
    for st in ["Defect Free"] + CLASS_NAMES:
        v = [rep["splits"][s]["photos_per_stratum"].get(st, 0) for s in S]
        md.append(f"| {st} | " + " | ".join(map(str, v)) + f" | {sum(v)} |")
    tot = [rep["splits"][s]["photos"] for s in S]
    md.append("| **Photos** | " + " | ".join(map(str, tot)) + f" | {sum(tot)} |")
    sc = [rep["splits"][s].get("scenes", 0) for s in S]
    md.append("| Scenes (independent shooting scenes) | " + " | ".join(map(str, sc)) + f" | {sum(sc)} |")
    md.append("| Images (train incl. augmented copies) | " + " | ".join(str(rep['splits'][s]['images']) for s in S)
              + f" | {sum(rep['splits'][s]['images'] for s in S)} |")
    md += ["", "## Per-class statistics", "",
           "| Class | Photos | Instances | Mean instances / photo | Median area (% of image) | Instances < 0.1% of image |",
           "|---|---:|---:|---:|---:|---:|"]
    for n in CLASS_NAMES:
        md.append(f"| {n} | {imgs[n]} | {inst[n]} | {ipi[n][0]:.1f} | {med[n]:.2f} | {tiny[n]:.0f}% |")
    md += ["", f"Defect-free photos: {imgs['Defect Free']}.", "",
           "Most common image sizes: " + ", ".join(f"{s} ({n})" for s, n in sizes), "",
           "## Data-quality notes", ""]
    for k, v in rep["notes"].items():
        md.append(f"- {k.replace('_', ' ')}: {v}")
    md.append(f"- photos shared between splits after re-split: {rep['output_leakage_photos']}")
    md.append(f"- scenes shared between splits after re-split: {rep.get('output_leakage_scenes', 'n/a')}")
    md += ["", "## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted(figs.iterdir())]
    (a.out / "eda_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
