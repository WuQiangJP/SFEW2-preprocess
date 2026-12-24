"""Iterate a few batches to prove the prepared manifest works in a DataLoader.

Usage:
    python examples/smoke_dataloader.py --manifest data/processed/manifest.csv \
        --data-root data/raw --split train --batch-size 16
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfew2.dataset import IGNORE_INDEX, SFEW2Dataset, build_dataloader  # noqa: E402
from sfew2.transforms import eval_transform, train_transform  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", default="train", choices=("train", "val", "test", "all"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()

    dataset = SFEW2Dataset(args.manifest, args.data_root, split=args.split)
    transform = train_transform(args.size) if args.split == "train" else eval_transform(args.size)
    loader = build_dataloader(
        args.manifest, args.data_root, split=args.split,
        batch_size=args.batch_size, transform=transform,
    )
    print(f"dataset={len(dataset)} batches={len(loader)} split={args.split}")

    histogram: collections.Counter[int] = collections.Counter()
    for index, (images, labels) in enumerate(loader):
        histogram.update(labels.tolist())
        print(f"batch {index}: images={tuple(images.shape)} dtype={images.dtype} "
              f"min={images.min():.3f} max={images.max():.3f} labels={labels.tolist()}")
        if index + 1 >= args.batches:
            break

    unknown = histogram.pop(IGNORE_INDEX, 0)
    print(f"label histogram in sampled batches: {dict(sorted(histogram.items()))}")
    if unknown:
        print(f"unlabelled samples (expected for the test split): {unknown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
