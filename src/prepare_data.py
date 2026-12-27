"""Build a clean, leakage-free, class-stratified subset of the Roboflow YOLOv11-seg export.

What it does
1. Reads every image/label pair from the export (train/valid/test).
2. Groups images into SCENES so near-identical images never sit in different splits:
   - augmented copies of one photo (same base name; some were in different splits = leakage),
   - burst / consecutive shots of the same fabric and defect (data/photo_groups.csv,
     made by group_photos.py; recomputed automatically if missing).
3. Gives each photo a class (stratum) from the 5 class folders (data/photo_classes.csv),
   falling back to its labels when the photo is not in a folder. A scene takes the most
   common class of its photos.
4. Samples `--fraction` of the photos of every class (whole scenes at a time), then splits
   the scenes 70/15/15. Train keeps every augmented copy; valid/test keep one copy per photo.
5. Writes YOLO-seg dataset + data.yaml, semantic PNG masks (for U-Net), manifest.csv
   and split_report.json.

Usage
    python src/prepare_data.py --src Febric_Defect_...zip --fraction 0.5
    # (optional) rebuild the photo -> class table from the 5 class zips/folders:
    python src/prepare_data.py --src <export> --raw-dirs Defect_Free.zip Hole_Defect.zip ...
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, load_rgb, objs_to_semantic_mask, photo_key, read_label, write_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "valid", "test"]
STRATA = ["Defect Free"] + CLASS_NAMES
FOLDER_TO_STRATUM = {
    "defect free": "Defect Free", "hole defect": "Hole", "missing yarn defect": "Missing Yarn",
    "needle mark defect": "Needle Mark", "stain defect": "Stain",
}


def find_export_root(src: Path, work: Path) -> Path:
    """Return the folder holding data.yaml; a .zip is extracted to <work>/_roboflow_src (re-extracted
    if a different zip was extracted there before)."""
    if src.is_file() and src.suffix == ".zip":
        dst = work / "_roboflow_src"
        tag = f"{src.name}|{src.stat().st_size}"
        marker = dst / ".source"
        if not (marker.exists() and marker.read_text() == tag):
            if dst.exists():
                shutil.rmtree(dst)
            print(f"Extracting {src.name} ...")
            with zipfile.ZipFile(src) as z:
                z.extractall(dst)
            marker.write_text(tag)
        src = dst
    hits = sorted(src.rglob("data.yaml"))
    if not hits:
        sys.exit(f"No data.yaml found under {src}")
    return hits[0].parent


def build_photo_classes(raw_dirs: list[Path], out_csv: Path) -> None:
    """Map photo_key -> class folder(s), from the 5 class folders or their zips."""
    rows = collections.defaultdict(set)
    for rd in raw_dirs:
        if rd.suffix == ".zip":
            names = [n for n in zipfile.ZipFile(rd).namelist() if not n.endswith("/")]
        else:
            names = [str(p.relative_to(rd.parent)) for p in rd.rglob("*") if p.is_file()]
        for n in names:
            folder = Path(n).parent.name.lower()
            if folder in FOLDER_TO_STRATUM:
                rows[photo_key(n)].add(FOLDER_TO_STRATUM[folder])
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo_key", "folder_classes"])
        for k in sorted(rows):
            w.writerow([k, "|".join(sorted(rows[k]))])
    print(f"Wrote {out_csv} ({len(rows)} photos)")


def load_photo_classes(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["photo_key"]: r["folder_classes"].split("|") for r in csv.DictReader(f)}


def sample_groups(gids: list[str], size: dict[str, int], target: int) -> list[str]:
    """Take groups in the given (shuffled) order until the photo count reaches `target`.
    A group that would overshoot by more than it helps is skipped in favour of a smaller one."""
    chosen, total = [], 0
    for g in gids:
        if total >= target:
            break
        if total + size[g] - target > target - total:
            continue
        chosen.append(g)
        total += size[g]
    return chosen


def split_groups(gids: list[str], size: dict[str, int], ratios: list[float]) -> dict[str, str]:
    """Assign groups (in the given shuffled order) to the split furthest below its target share."""
    total = sum(size[g] for g in gids)
    target = [r * total for r in ratios]
    count = [0, 0, 0]
    out = {}
    for g in gids:
        i = max(range(3), key=lambda j: ((target[j] - count[j]) / target[j] if target[j] else -1, -j))
        out[g] = SPLITS[i]
        count[i] += size[g]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="Roboflow export (.zip or extracted folder)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--fraction", type=float, default=0.5, help="share of photos to use (per class)")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--photo-classes", type=Path, default=ROOT / "data" / "photo_classes.csv")
    ap.add_argument("--groups", type=Path, default=ROOT / "data" / "photo_groups.csv",
                    help="scene groups from group_photos.py (recomputed if missing or incomplete)")
    ap.add_argument("--raw-dirs", type=Path, nargs="*", help="5 class folders/zips to (re)build --photo-classes")
    ap.add_argument("--no-masks", action="store_true", help="skip semantic PNG masks")
    args = ap.parse_args()
    assert 0 < args.fraction <= 1 and abs(sum(args.ratios) - 1) < 1e-6

    args.out.mkdir(parents=True, exist_ok=True)
    export = find_export_root(args.src, args.out.parent)
    if args.raw_dirs:
        build_photo_classes(args.raw_dirs, args.photo_classes)
    folder_cls = load_photo_classes(args.photo_classes)

    # ---- 1. collect all copies, grouped by source photo
    notes = collections.Counter()
    photos: dict[str, list[dict]] = collections.defaultdict(list)
    for s in SPLITS:
        for img in sorted((export / s / "images").glob("*")):
            lbl = export / s / "labels" / (img.stem + ".txt")
            raw_lines = [ln.split() for ln in lbl.read_text().splitlines() if ln.strip()] if lbl.exists() else []
            objs = read_label(lbl)
            notes["bbox_converted_to_polygon"] += sum(len(t) == 5 for t in raw_lines)
            notes["invalid_lines_dropped"] += len(raw_lines) - len(objs)
            photos[photo_key(img.name)].append({"img": img, "objs": objs, "orig_split": s})

    notes["photos_in_more_than_one_original_split"] = sum(
        len({c["orig_split"] for c in cs}) > 1 for cs in photos.values())
    notes["augmented_copies_total"] = sum(len(cs) - 1 for cs in photos.values())

    # ---- 2. scene groups
    from group_photos import build_groups, load_groups, write_groups
    group_of = load_groups(args.groups)
    if set(group_of) != set(photos):
        print(f"{args.groups.name} missing or does not match this export -> computing scene groups ...")
        group_of, _ = build_groups({k: [c["img"] for c in v] for k, v in photos.items()})
        write_groups(group_of, args.groups)
    members = collections.defaultdict(list)
    for k in sorted(photos):
        members[group_of[k]].append(k)
    notes["scene_groups"] = len(members)
    notes["scene_groups_with_several_photos"] = sum(len(m) > 1 for m in members.values())
    notes["photos_in_multi_photo_scenes"] = sum(len(m) for m in members.values() if len(m) > 1)

    # ---- 3. one stratum per photo, then per scene
    def stratum(key: str, copies: list[dict]) -> str:
        inst = collections.Counter(c for cp in copies for c, _ in cp["objs"])
        fc = folder_cls.get(key, [])
        if len(fc) == 1:
            return fc[0]
        if len(fc) > 1:  # photo filed in 2 folders: take the one with most labelled instances
            return max(sorted(fc), key=lambda n: inst.get(CLASS_NAMES.index(n), -1) if n in CLASS_NAMES else -1)
        notes["photos_without_folder_class"] += 1
        return CLASS_NAMES[inst.most_common(1)[0][0]] if inst else "Defect Free"

    photo_stratum = {k: stratum(k, photos[k]) for k in sorted(photos)}
    for k, st in photo_stratum.items():
        has_lbl = any(cp["objs"] for cp in photos[k])
        notes["defect_free_folder_but_has_masks"] += st == "Defect Free" and has_lbl
        notes["defect_folder_but_no_masks"] += st != "Defect Free" and not has_lbl
    source_count = collections.Counter(photo_stratum.values())

    def group_stratum(gid: str) -> str:  # most common class in the scene; ties -> rarer class
        c = collections.Counter(photo_stratum[k] for k in members[gid])
        return max(c, key=lambda s: (c[s], -source_count[s], s))

    size = {g: len(m) for g, m in members.items()}
    by_stratum = collections.defaultdict(list)
    for g in sorted(members):
        by_stratum[group_stratum(g)].append(g)

    # ---- 4. sample fraction per stratum (whole scenes), then split scenes per stratum
    rng = random.Random(args.seed)
    split_of_group: dict[str, str] = {}
    for st in STRATA:
        gids = by_stratum.get(st, [])[:]
        rng.shuffle(gids)
        target = round(sum(size[g] for g in gids) * args.fraction)
        chosen = sample_groups(gids, size, target)
        rng.shuffle(chosen)
        split_of_group.update(split_groups(chosen, size, args.ratios))
    assign = {k: split_of_group[g] for g, m in members.items() if g in split_of_group for k in m}

    # ---- 5. write dataset
    yolo = args.out / "yolo"
    masks_dir = args.out / "masks"
    for d in (yolo, masks_dir):
        if d.exists():
            shutil.rmtree(d)
    for s in SPLITS:
        (yolo / s / "images").mkdir(parents=True)
        (yolo / s / "labels").mkdir(parents=True)
        if not args.no_masks:
            (masks_dir / s).mkdir(parents=True)

    manifest = []
    for key, split in sorted(assign.items()):
        copies = photos[key]
        if split != "train":  # one copy only; prefer the un-augmented one from original valid/test
            copies = sorted(copies, key=lambda c: (c["orig_split"] == "train", c["img"].name))[:1]
        for cp in copies:
            img, objs = cp["img"], cp["objs"]
            shutil.copy2(img, yolo / split / "images" / img.name)
            write_label(yolo / split / "labels" / (img.stem + ".txt"), objs)
            w, h = load_rgb(img).size  # upright size (same as the trainer sees)
            if not args.no_masks:
                Image.fromarray(objs_to_semantic_mask(objs, w, h)).save(masks_dir / split / (img.stem + ".png"))
            manifest.append({
                "split": split, "image": img.name, "photo_key": key, "scene": group_of[key],
                "stratum": photo_stratum[key], "orig_split": cp["orig_split"], "width": w, "height": h,
                "n_instances": len(objs), "classes": "|".join(sorted({CLASS_NAMES[c] for c, _ in objs})),
            })

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    (args.out / "data.yaml").write_text(
        f"path: {yolo.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(CLASS_NAMES)}\nnames: {json.dumps(CLASS_NAMES)}\n")

    # ---- 6. report
    rep = {"fraction": args.fraction, "ratios": args.ratios, "seed": args.seed,
           "source_images": sum(len(c) for c in photos.values()), "source_photos": len(photos),
           "photos_per_stratum_source": {s: source_count.get(s, 0) for s in STRATA},
           "notes": dict(notes), "splits": {}}
    for s in SPLITS:
        rows = [r for r in manifest if r["split"] == s]
        inst = collections.Counter()
        for r in rows:
            for c, _ in read_label(yolo / s / "labels" / (Path(r["image"]).stem + ".txt")):
                inst[CLASS_NAMES[c]] += 1
        seen = {(r["photo_key"], r["stratum"]) for r in rows}
        rep["splits"][s] = {
            "images": len(rows), "photos": len(seen), "scenes": len({r["scene"] for r in rows}),
            "photos_per_stratum": {st: sum(1 for _, x in seen if x == st) for st in STRATA},
            "images_without_defect": sum(r["n_instances"] == 0 for r in rows),
            "instances_per_class": {c: inst.get(c, 0) for c in CLASS_NAMES},
        }
    used = collections.Counter(r["stratum"] for r in {(r["photo_key"], r["stratum"]): r for r in manifest}.values())
    rep["photos_per_stratum_used"] = {s: used.get(s, 0) for s in STRATA}
    # leakage checks on the output: no photo and no scene may appear in two splits
    for col, name in (("photo_key", "output_leakage_photos"), ("scene", "output_leakage_scenes")):
        owners = collections.defaultdict(set)
        for r in manifest:
            owners[r[col]].add(r["split"])
        rep[name] = sum(len(v) > 1 for v in owners.values())
    assert rep["output_leakage_photos"] == 0 and rep["output_leakage_scenes"] == 0, "leakage!"
    (args.out / "split_report.json").write_text(json.dumps(rep, indent=2))

    for s in SPLITS:
        r = rep["splits"][s]
        print(f"{s:<6} {r['photos']:>5} photos ({r['images']} images, {r['scenes']} scenes)  "
              + "  ".join(f"{k}: {v}" for k, v in r["photos_per_stratum"].items()))
    tot = sum(rep["splits"][s]["photos"] for s in SPLITS)
    print(f"total  {tot:>5} photos = " + ", ".join(
        f"{rep['splits'][s]['photos'] / tot:.1%} {s}" for s in SPLITS))
    print("used per class:", {s: f"{rep['photos_per_stratum_used'][s]}/{source_count[s]}" for s in STRATA})
    print("notes:", dict(notes))
    print(f"Leakage check: 0 photos and 0 scenes shared between splits. Dataset ready: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
