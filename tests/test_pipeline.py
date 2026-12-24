"""End-to-end checks for the prepare stage and the torch dataset."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfew2 import prepare  # noqa: E402

WIDTH, HEIGHT = 143, 181


def _make_corpus(root: Path, layout: dict[str, dict[str, int]], unlabelled_test: int = 0) -> Path:
    """Write a tiny synthetic corpus with the same 143x181 geometry."""
    from PIL import Image

    for split, classes in layout.items():
        for label, count in classes.items():
            directory = root / split / label
            directory.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                name = f"SomeMovie_{index + 1:09d}_{index + 1:08d}.png"
                Image.new("RGB", (WIDTH, HEIGHT), (index % 256, 0, 0)).save(directory / name)
    if unlabelled_test:
        directory = root / "Test" / "Test_Aligned_Faces"
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(unlabelled_test):
            name = f"OtherMovie_{index + 1:09d}_{index + 1:08d}.png"
            Image.new("RGB", (WIDTH, HEIGHT), (0, index % 256, 0)).save(directory / name)
    return root


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    raw = _make_corpus(
        tmp_path / "raw",
        {"Train": {"Angry": 3, "Happy": 2}, "Val": {"Sad": 2}},
        unlabelled_test=2,
    )
    return raw


def test_manifest_columns_and_labels(corpus: Path, tmp_path: Path) -> None:
    rows = prepare.build_manifest(corpus, strict=True)
    assert list(rows[0]) == list(prepare.MANIFEST_FIELDS)
    assert len(rows) == 9
    splits = {row["split"] for row in rows}
    assert splits == {"train", "val", "test"}

    by_label = {row["label"]: row for row in rows if row["label"]}
    assert by_label["Angry"]["label_id"] == prepare.CLASS_TO_ID["Angry"] == 0
    assert by_label["Sad"]["label_id"] == prepare.CLASS_TO_ID["Sad"] == 5

    test_rows = [row for row in rows if row["split"] == "test"]
    assert all(row["label"] == "" and row["label_id"] == -1 for row in test_rows)


def test_frame_parsing_keeps_underscored_titles(corpus: Path) -> None:
    rows = prepare.build_manifest(corpus, strict=True)
    assert all(row["movie"] == "SomeMovie" for row in rows if row["label"])
    assert all(len(row["clip"]) == 9 and len(row["frame"]) == 8 for row in rows)


def test_manifest_roundtrip(corpus: Path, tmp_path: Path) -> None:
    rows = prepare.build_manifest(corpus, strict=True)
    out = tmp_path / "processed" / "manifest.csv"
    prepare.write_manifest(rows, out)
    with out.open(newline="", encoding="utf-8") as handle:
        reloaded = list(csv.DictReader(handle))
    assert len(reloaded) == len(rows)
    assert reloaded[0]["path"] == rows[0]["path"]


def test_verify_flags_distribution_drift(corpus: Path) -> None:
    rows = prepare.build_manifest(corpus, strict=True)
    with pytest.raises(SystemExit):
        prepare.verify(rows, strict=True)
    report = prepare.verify(rows, strict=False)
    assert report["train"]["matches"] is False


def test_extract_rejects_zip_slip(tmp_path: Path) -> None:
    import zipfile

    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.png", b"x")
    with pytest.raises(ValueError):
        prepare.extract(archive, tmp_path / "out")


def test_dataloader_yields_batches(corpus: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from sfew2.dataset import SFEW2Dataset, build_dataloader
    from sfew2.transforms import eval_transform, train_transform

    rows = prepare.build_manifest(corpus, strict=True)
    manifest = tmp_path / "manifest.csv"
    prepare.write_manifest(rows, manifest)

    dataset = SFEW2Dataset(manifest, corpus, split="train")
    assert len(dataset) == 5
    image, label = dataset[0]
    assert image.size == (WIDTH, HEIGHT) and isinstance(label, int)

    loader = build_dataloader(manifest, corpus, split="train", batch_size=2,
                              transform=train_transform(64))
    images, labels = next(iter(loader))
    assert images.shape == (2, 3, 64, 64)
    assert labels.dtype.is_floating_point is False
    assert int(labels.min()) >= 0 and int(labels.max()) < len(prepare.CLASSES)

    test_loader = build_dataloader(manifest, corpus, split="test", batch_size=2,
                                   transform=eval_transform(64))
    test_images, test_labels = next(iter(test_loader))
    assert test_images.shape == (2, 3, 64, 64)
    assert set(test_labels.tolist()) == {-1}


def test_dataloader_rejects_unknown_split(corpus: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from sfew2.dataset import SFEW2Dataset

    rows = prepare.build_manifest(corpus, strict=True)
    manifest = tmp_path / "manifest.csv"
    prepare.write_manifest(rows, manifest)
    with pytest.raises(ValueError):
        SFEW2Dataset(manifest, corpus, split="holdout")
