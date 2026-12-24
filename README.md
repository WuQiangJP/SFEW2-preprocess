# SFEW 2.0 preprocessing pipeline

**English** | [日本語](README.ja.md)

[![tests](https://github.com/WuQiangJP/SFEW2-preprocess/actions/workflows/tests.yml/badge.svg)](https://github.com/WuQiangJP/SFEW2-preprocess/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Dataset: non-commercial](https://img.shields.io/badge/dataset-non--commercial%20research-orange.svg)](NOTICE.md)

Turns the raw SFEW 2.0 archive into a verified manifest plus a PyTorch `Dataset`
that a training loop can consume directly. No image copies are produced: the
manifest points at the extracted corpus, and resizing/normalisation happen in the
transform pipeline.

**Status:** working, verified against the full corpus (1694 images). GitHub
Actions runs the suite on Python 3.10 and 3.12 without torch, and on Python 3.12
with torch CPU so the DataLoader tests actually execute.
**Scope:** data acquisition, validation, manifest generation, DataLoader. Model
training and evaluation are intentionally out of scope.

## What the corpus actually contains

Measured on the archive this project targets (2026-12-24):

| split | images | labels |
| --- | --- | --- |
| train | 891 | 7 classes |
| val | 431 | 7 classes |
| test | 372 | none (held back by the EmotiW 2015 organisers) |
| **total** | **1694** | |

- Every image is a **143x181 RGB PNG**, the native geometry of the actual release.
- Class distribution matches the published SFEW 2.0 numbers exactly
  (train + val = 1322 images): angry 255, disgust 75, fear 124, happy 256,
  neutral 228, sad 234, surprise 150.
- **2 duplicate groups** exist inside `val` (three byte-identical `Happy` frames
  from clip `21_001010160`, two identical `Surprise` frames from `Unstoppable_004406878`).
  They are same-class and same-split, so they inflate val metrics slightly but do
  not leak information. Drop them from the manifest if you care.
- No image is shared between splits (`cross-split duplicates: 0`).
- Four file names deviate from the usual `Movie_<9 digits>_<8 digits>.png`
  pattern (two movies joined with a dash, two frames with a double underscore);
  the parser handles all of them and keeps the movie title intact.

## Quickstart

```bash
pip install -r requirements.txt

# 1) acquire + validate + describe
python -m sfew2.prepare --out data/processed --raw-dir data/raw

# 2) smoke-test the loader
python examples/smoke_dataloader.py --manifest data/processed/manifest.csv \
    --data-root data/raw --split train --batch-size 16

# 3) tests
python -m pytest -q tests/
```

`prepare` downloads the archive when `--zip` is not given. To reuse an archive
you already have:

```bash
python -m sfew2.prepare --zip /path/to/datasetsfew.zip --raw-dir data/raw --out data/processed
```

Unauthenticated access to the mirror worked while this project was built, but it
is a community upload, so treat `--zip` as the reliable path.

## Outputs of the prepare stage

```
data/processed/
├── manifest.csv      # path, split, label, label_id, movie, clip, frame, width, height, sha256
├── class_map.json    # {"classes": [...], "class_to_id": {...}}
├── stats.json        # counts, sizes, duplicates, reference check
└── stats.md          # human-readable version of stats.json
```

`label_id` follows the fixed order `Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise`
(0-6). The test split carries `label = ""` and `label_id = -1`.

The prepare stage needs only Pillow, so it runs where torch is unavailable.

## Using the DataLoader

```python
from sfew2.dataset import build_dataloader
from sfew2.transforms import eval_transform, train_transform

train_loader = build_dataloader(
    "data/processed/manifest.csv", "data/raw", split="train",
    batch_size=32, transform=train_transform(224),
)
val_loader = build_dataloader(
    "data/processed/manifest.csv", "data/raw", split="val",
    batch_size=32, transform=eval_transform(224),
)

for images, labels in train_loader:
    ...  # images: float32 [B, 3, 224, 224], labels: int64 [B]
```

`SFEW2Dataset` also accepts `split="test"` (labels are `-1`) and
`return_path=True` when you need file names for a submission or an error analysis.
Run from the repository root, or set `PYTHONPATH` to it.

## Measured output

```
$ python examples/smoke_dataloader.py --split train --batch-size 16 --batches 2
dataset=891 batches=56 split=train
batch 0: images=(16, 3, 224, 224) dtype=torch.float32 min=-2.118 max=1.684 labels=[3, 6, 5, 4, 1, 4, ...]
...
$ python -m pytest -q tests/
7 passed in 2.00s
```

Verified with Python 3.12.16, torch 2.16.0+cpu, torchvision 0.29.2+cpu, Pillow 13.0.0.

## Project conventions

- `sfew2/prepare.py` must stay torch-free; only `sfew2/dataset.py` and
  `sfew2/transforms.py` may import torch.
- The manifest schema is fixed: `path, split, label, label_id, movie, clip, frame,
  width, height, sha256`. Downstream code relies on `label_id = -1` meaning
  "unlabelled".
- Dataset bytes never enter the repository, in any form (originals, resized copies,
  tensors, archives). `.gitignore` blocks `data/`, `*.zip` and image extensions on
  purpose.
- A default run fails loudly when the class distribution drifts from the reference
  counts; `--no-strict` is only for partial corpora.
- Frame-name parsing keeps working for dashed movie joins and double-underscore
  frames. Add a test whenever that regex changes.

## Licence

Code in this repository is released under the MIT licence (see `LICENSE`, which
is kept as plain MIT text so GitHub detects it correctly). That licence is
deliberately limited to code: the SFEW 2.0 dataset is **not** covered by it and is
**not** distributed here, and it cannot be redistributed under MIT or any other
permissive licence.

## Data licence and redistribution

See [`NOTICE.md`](NOTICE.md) for the full dataset notice. In short: SFEW 2.0 is
distributed under an academic, non-commercial, not-for-profit licence
that forbids redistribution without written approval from the authors
(Abhinav Dhall, Roland Goecke, Simon Lucey, Tom Gedeon). This repository therefore
ships **code only**: `data/` plus `*.zip` and image files are git-ignored, and no
dataset content is committed. Fetch the archive yourself and cite:

> A. Dhall, R. Goecke, S. Lucey and T. Gedeon, "Static Facial Expressions in Tough
> Conditions: Data, Evaluation Protocol and Benchmark", ICCV 2011 Workshop BeFIT.

> A. Dhall, O. V. Ramana Murthy, R. Goecke, J. Joshi and T. Gedeon, "Video and Image
> based Emotion Recognition Challenges in the Wild: EmotiW 2015", ICMI 2015.
