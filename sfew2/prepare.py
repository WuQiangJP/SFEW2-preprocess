"""Acquire, validate and describe the SFEW 2.0 corpus.

This module only needs the standard library and Pillow, so the prepare stage
runs in environments where torch is not installed.

The raw archive is the Kaggle mirror ``vlntnstarodub/datasetsfew``. At the time
of writing its public download endpoint answered without credentials, but the
community mirror may disappear or change layout at any time, so ``--zip`` lets
you supply an archive you already have.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

DATASET_REF = "vlntnstarodub/datasetsfew"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/" + DATASET_REF

CLASSES = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}

SPLIT_DIRS = {"Train": "train", "Val": "val", "Test": "test"}
LABEL_DIRS = {name.lower(): name for name in CLASSES}

# Reference distribution of the release this project targets. ``test`` images
# are unlabelled by construction: the EmotiW 2015 organisers never published
# the SFEW 2.0 test labels.
EXPECTED = {
    "train": {"Angry": 178, "Disgust": 52, "Fear": 78, "Happy": 184,
              "Neutral": 144, "Sad": 161, "Surprise": 94},
    "val": {"Angry": 77, "Disgust": 23, "Fear": 46, "Happy": 72,
            "Neutral": 84, "Sad": 73, "Surprise": 56},
    "test": {"unlabelled": 372},
}

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
# Frame ids look like "AlexEmma_003716360_00000040". Movie titles may contain
# underscores ("50_50_001910760_00000015"), may be joined with a dash
# ("OceansTwelve-001817760_00000010"), and two frames use a double underscore
# ("IAmSam_013827920__00000101"), so both separators accept one or two characters.
FRAME_RE = re.compile(
    r"^(?P<movie>.+)[-_]{1,2}(?P<clip>\d{9})[-_]{1,2}(?P<frame>\d{8})$"
)

MANIFEST_FIELDS = (
    "path", "split", "label", "label_id", "movie", "clip", "frame",
    "width", "height", "sha256",
)


def download(dest: Path, url: str = DOWNLOAD_URL) -> Path:
    """Download the raw archive to ``dest`` unless it is already there."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"archive already present: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "sfew2-preprocess"})
    written = 0
    with urllib.request.urlopen(request, timeout=300) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
    print(f"downloaded {written} bytes -> {dest}")
    return dest


def extract(archive: Path, dest: Path, force: bool = False) -> Path:
    """Extract ``archive`` into ``dest`` with basic zip-slip protection."""
    if dest.exists() and any(dest.iterdir()) and not force:
        print(f"reusing extracted files: {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            target = (dest / member).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe path in archive: {member}")
        bundle.extractall(dest)
    print(f"extracted {len(bundle.namelist())} entries -> {dest}")
    return dest


def iter_images(raw_root: Path) -> Iterator[tuple[Path, str, str]]:
    """Yield ``(path, split, label)`` triples found under ``raw_root``."""
    for path in sorted(raw_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = path.relative_to(raw_root).parts
        if len(parts) < 2:
            continue
        split = SPLIT_DIRS.get(parts[0])
        if split is None:
            continue
        if split == "test":
            yield path, split, ""
            continue
        label = LABEL_DIRS.get(parts[-2].lower())
        if label is None:
            raise ValueError(f"unknown label directory for {path}")
        yield path, split, label


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(raw_root: Path, strict: bool = True) -> list[dict]:
    """Scan ``raw_root`` and return manifest rows (one per image)."""
    from PIL import Image

    rows: list[dict] = []
    for path, split, label in iter_images(raw_root):
        match = FRAME_RE.match(path.stem)
        if match is None:
            if strict:
                raise ValueError(f"unexpected file name: {path}")
            movie, clip, frame = "", "", ""
        else:
            movie, clip, frame = match.group("movie"), match.group("clip"), match.group("frame")
        with Image.open(path) as image:
            width, height = image.size
            if strict and image.mode != "RGB":
                raise ValueError(f"unexpected colour mode {image.mode} for {path}")
        rows.append({
            "path": path.relative_to(raw_root).as_posix(),
            "split": split,
            "label": label,
            "label_id": CLASS_TO_ID[label] if label else -1,
            "movie": movie,
            "clip": clip,
            "frame": frame,
            "width": width,
            "height": height,
            "sha256": sha256_of(path),
        })
    rows.sort(key=lambda row: (row["split"], row["label_id"], row["path"]))
    return rows


def verify(rows: Iterable[dict], strict: bool) -> dict:
    """Compare observed counts with the reference distribution."""
    observed: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        observed[row["split"]][row["label"] or "unlabelled"] += 1
    report = {}
    for split, expected in EXPECTED.items():
        actual = dict(observed.get(split, {}))
        matches = actual == expected
        report[split] = {"expected": expected, "observed": actual, "matches": matches}
    if strict:
        mismatch = [name for name, info in report.items() if not info["matches"]]
        if mismatch:
            detail = "\n".join(
                f"  {name}: expected {report[name]['expected']} got {report[name]['observed']}"
                for name in mismatch
            )
            raise SystemExit(f"distribution check failed for: {', '.join(mismatch)}\n{detail}")
    return report


def summarise(rows: list[dict]) -> dict:
    """Collect the statistics written to ``stats.json`` / ``stats.md``."""
    per_split = Counter(row["split"] for row in rows)
    per_class = {split: Counter() for split in per_split}
    sizes = Counter()
    for row in rows:
        per_class[row["split"]][row["label"] or "unlabelled"] += 1
        sizes[(row["width"], row["height"])] += 1

    digests = Counter(row["sha256"] for row in rows)
    duplicates = {digest: count for digest, count in digests.items() if count > 1}
    # Cross-split reuse of the same pixels would leak training data into eval.
    cross_split = defaultdict(set)
    for row in rows:
        if digests[row["sha256"]] > 1:
            cross_split[row["sha256"]].add(row["split"])
    leaked = {digest: sorted(splits) for digest, splits in cross_split.items() if len(splits) > 1}

    movies = Counter(row["movie"] for row in rows if row["movie"])
    return {
        "images": len(rows),
        "per_split": dict(per_split),
        "per_class": {split: dict(counter) for split, counter in per_class.items()},
        "image_sizes": {f"{w}x{h}": count for (w, h), count in sizes.most_common()},
        "unique_sha256": len(digests),
        "duplicate_sha256": len(duplicates),
        "cross_split_duplicates": len(leaked),
        "movies": len(movies),
        "classes": list(CLASSES),
    }


def format_markdown(summary: dict, verification: dict) -> str:
    lines = ["# SFEW 2.0 corpus statistics", ""]
    lines.append(f"- images: **{summary['images']}**")
    for split, count in summary["per_split"].items():
        lines.append(f"- {split}: {count}")
    lines.append(f"- image sizes: {summary['image_sizes']}")
    lines.append(f"- unique images (sha256): {summary['unique_sha256']}")
    lines.append(f"- duplicate images: {summary['duplicate_sha256']}")
    lines.append(f"- cross-split duplicates: {summary['cross_split_duplicates']}")
    lines.append("")
    lines.append("## Per-class counts")
    lines.append("")
    lines.append("| class | " + " | ".join(summary["per_split"]) + " |")
    lines.append("|---" * (len(summary["per_split"]) + 1) + "|")
    for name in list(CLASSES) + ["unlabelled"]:
        cells = [str(summary["per_class"][split].get(name, 0)) for split in summary["per_split"]]
        if all(cell == "0" for cell in cells):
            continue
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Reference check")
    lines.append("")
    for split, info in verification.items():
        status = "match" if info["matches"] else "MISMATCH"
        lines.append(f"- {split}: {status}")
    lines.append("")
    return "\n".join(lines)


def write_manifest(rows: list[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out_csv}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sfew2.prepare",
        description="Download, verify and describe the SFEW 2.0 corpus.",
    )
    parser.add_argument("--out", type=Path, default=Path("data/processed"),
                        help="directory for manifest.csv, class_map.json, stats.json, stats.md")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"),
                        help="where the archive is extracted")
    parser.add_argument("--zip", dest="archive", type=Path,
                        help="use this archive instead of downloading")
    parser.add_argument("--force-extract", action="store_true",
                        help="extract again even if --raw-dir already has files")
    parser.add_argument("--no-strict", action="store_true",
                        help="warn instead of failing when counts differ from the reference")
    args = parser.parse_args(argv)

    strict = not args.no_strict
    archive = args.archive or download(args.out.parent / "sfew2-raw.zip")
    raw_root = extract(archive, args.raw_dir, force=args.force_extract)

    rows = build_manifest(raw_root, strict=strict)
    verification = verify(rows, strict=strict)
    summary = summarise(rows)

    write_manifest(rows, args.out / "manifest.csv")
    (args.out / "class_map.json").write_text(
        json.dumps({"classes": list(CLASSES), "class_to_id": CLASS_TO_ID}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "stats.json").write_text(
        json.dumps({"summary": summary, "verification": verification}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "stats.md").write_text(format_markdown(summary, verification), encoding="utf-8")
    print(f"wrote class_map.json, stats.json, stats.md -> {args.out}")
    print(f"images={summary['images']} splits={summary['per_split']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
