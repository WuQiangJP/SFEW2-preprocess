"""Torch ``Dataset`` and ``DataLoader`` helpers built on the prepared manifest."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterable

from PIL import Image
from torch.utils.data import DataLoader, Dataset

IGNORE_INDEX = -1
SPLITS = ("train", "val", "test")


class SFEW2Dataset(Dataset):
    """Reads ``manifest.csv`` written by :mod:`sfew2.prepare`.

    ``label`` is ``IGNORE_INDEX`` (-1) for the unlabelled test split, so the same
    class can serve training, validation and inference.
    """

    def __init__(
        self,
        manifest: str | Path,
        data_root: str | Path,
        split: str | None = "train",
        transform: Callable | None = None,
        return_path: bool = False,
    ) -> None:
        self.manifest = Path(manifest)
        self.data_root = Path(data_root)
        self.transform = transform
        self.return_path = return_path
        if not self.manifest.is_file():
            raise FileNotFoundError(f"manifest not found: {self.manifest}")
        if split not in (*SPLITS, None, "all"):
            raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")

        with self.manifest.open(newline="", encoding="utf-8") as handle:
            rows: Iterable[dict] = list(csv.DictReader(handle))
        self.samples: list[tuple[Path, int, str]] = [
            (self.data_root / row["path"], int(row["label_id"]), row["path"])
            for row in rows
            if split in (None, "all") or row["split"] == split
        ]
        if not self.samples:
            raise ValueError(f"no rows for split {split!r} in {self.manifest}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, relative = self.samples[index]
        with Image.open(path) as image:
            tensor = image.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(tensor)
        if self.return_path:
            return tensor, label, relative
        return tensor, label


def build_dataloader(
    manifest: str | Path,
    data_root: str | Path,
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 0,
    transform: Callable | None = None,
    shuffle: bool | None = None,
    pin_memory: bool = False,
    **loader_kwargs,
) -> DataLoader:
    """Wrap :class:`SFEW2Dataset` in a ``DataLoader``.

    ``shuffle`` defaults to True for the train split and False otherwise.
    ``num_workers`` defaults to 0 because several sandboxes cannot spawn workers.
    """
    dataset = SFEW2Dataset(manifest, data_root, split=split, transform=transform)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **loader_kwargs,
    )
