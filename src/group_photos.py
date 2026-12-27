"""Group photos of the same scene so they never end up in different splits.

Why: the dataset contains burst / consecutive shots of the SAME fabric and the SAME defect, taken
seconds apart and saved under different file names (e.g. IMG_20260714_155843 and ..._155844).
If one is in train and its near-twin in test, test scores are inflated.

Rule (conservative and checkable). Two photos are the same scene when EITHER
(A) they are CONSECUTIVE in capture order, taken close together, AND look nearly identical:
  * names with a timestamp  IMG_YYYYMMDD_HHMMSS : next photo taken <= --max-gap-s seconds later
  * names with a counter    IMG_NNNN             : next number within --max-seq-gap
  * names like              F003_clean_...       : same F-number
  * similarity: normalised cross-correlation of 24x24 colour thumbnails >= --min-sim,
    taking the best match over the 8 rotations/flips (augmented copies are rotated).
OR (B) they were taken within --near-gap-s seconds (or --near-seq-gap counter steps) of each other,
not necessarily consecutively, and are VERY similar (>= --near-min-sim). This catches the same
fabric re-shot after an unrelated photo in between.
Linking only nearby photos keeps a session that moves on to a different fabric in separate groups.
All augmented copies of one photo (same base name) are always one group.

Output: CSV  photo_key,group  (group = first photo_key of the group, so it is stable).

    python src/group_photos.py --src <roboflow export .zip or folder> --out data/photo_groups.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMG_EXTS, load_rgb, photo_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THUMB = 24


def capture_stamp(key: str):
    """(kind, value) describing capture order, or None if the name has no usable order."""
    m = re.match(r"IMG_(\d{8})_(\d{6})", key)
    if m:
        try:
            return "t", datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
        except ValueError:
            return None
    m = re.match(r"IMG_(\d{4})(?!\d)", key)
    if m:
        return "n", int(m.group(1))
    m = re.match(r"F(\d{3})_", key)
    if m:
        return "f", int(m.group(1))
    return None


def signature(path: Path) -> np.ndarray:
    """8 x (24*24*3) zero-mean, unit-norm thumbnails: one per rotation/flip."""
    im = load_rgb(path)
    out = np.zeros((8, THUMB * THUMB * 3), np.float32)
    for t in range(8):
        x = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if t >= 4 else im
        x = x.rotate(90 * (t % 4), expand=True).resize((THUMB, THUMB), Image.BOX)
        v = np.asarray(x, np.float32).ravel()
        v -= v.mean()
        out[t] = v / (np.linalg.norm(v) + 1e-6)
    return out


def similarity(sa: list[np.ndarray], sb: list[np.ndarray]) -> float:
    """Best match between any copy of photo A (upright) and any copy of B in any rotation/flip."""
    return float(max((a[0] @ b.T).max() for a in sa for b in sb))


def build_groups(photo_paths: dict[str, list[Path]], max_gap_s: float = 120, max_seq_gap: int = 3,
                 min_sim: float = 0.9, near_gap_s: float = 60, near_seq_gap: int = 2,
                 near_min_sim: float = 0.95, verbose: bool = True):
    keys = sorted(photo_paths)
    if verbose:
        print(f"Computing thumbnails for {sum(map(len, photo_paths.values()))} images ...")
    sig = {k: [signature(p) for p in sorted(photo_paths[k])] for k in keys}
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b, gap, s, rule):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            links.append((a, b, gap, s, rule))

    links = []
    stamps = {k: capture_stamp(k) for k in keys}
    for kind, gap_max, near_max in (("t", max_gap_s, near_gap_s), ("n", max_seq_gap, near_seq_gap), ("f", 0, 0)):
        seq = sorted((stamps[k][1], k) for k in keys if stamps[k] and stamps[k][0] == kind)
        # (A) consecutive photos
        for (va, a), (vb, b) in zip(seq, seq[1:]):
            if vb - va <= gap_max:
                s = similarity(sig[a], sig[b])
                if s >= min_sim:
                    union(a, b, vb - va, s, "consecutive")
        # (B) any two photos close in time that are very similar
        for i, (va, a) in enumerate(seq):
            for vb, b in seq[i + 2:]:  # i+1 is the consecutive case above
                if vb - va > near_max:
                    break
                if find(a) != find(b):
                    s = similarity(sig[a], sig[b])
                    if s >= near_min_sim:
                        union(a, b, vb - va, s, "nearby")
    members = collections.defaultdict(list)
    for k in keys:
        members[find(k)].append(k)
    group_of = {k: min(m) for m in members.values() for k in m}
    return group_of, links


def collect_photos(export: Path) -> dict[str, list[Path]]:
    photos = collections.defaultdict(list)
    for p in sorted(export.glob("*/images/*")):
        if p.suffix.lower() in IMG_EXTS:
            photos[photo_key(p.name)].append(p)
    return photos


def write_groups(group_of: dict[str, str], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo_key", "group"])
        for k in sorted(group_of):
            w.writerow([k, group_of[k]])


def load_groups(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["photo_key"]: r["group"] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="Roboflow export (.zip or extracted folder)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "photo_groups.csv")
    ap.add_argument("--max-gap-s", type=float, default=120)
    ap.add_argument("--max-seq-gap", type=int, default=3)
    ap.add_argument("--min-sim", type=float, default=0.9)
    ap.add_argument("--near-gap-s", type=float, default=60)
    ap.add_argument("--near-seq-gap", type=int, default=2)
    ap.add_argument("--near-min-sim", type=float, default=0.95)
    a = ap.parse_args()
    from prepare_data import find_export_root
    export = find_export_root(a.src, ROOT / "data")
    group_of, links = build_groups(collect_photos(export), a.max_gap_s, a.max_seq_gap, a.min_sim,
                                   a.near_gap_s, a.near_seq_gap, a.near_min_sim)
    write_groups(group_of, a.out)
    sizes = collections.Counter(collections.Counter(group_of.values()).values())
    print(f"{len(group_of)} photos -> {len(set(group_of.values()))} scene groups "
          f"({sum(l[4] == 'consecutive' for l in links)} consecutive + {sum(l[4] == 'nearby' for l in links)} "
          f"nearby links). Group sizes: {dict(sorted(sizes.items()))}")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
