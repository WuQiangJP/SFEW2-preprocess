# Changelog

All notable changes to this project are documented here. Dates are in UTC+8.

## [0.1.0] - 2026-12-24

### Added

- `sfew2/prepare.py`: downloads the archive, extracts it with zip-slip protection,
  validates geometry (143x181, RGB) and the split/class counts against the published
  SFEW 2.0 distribution, and writes `manifest.csv`, `class_map.json`, `stats.json`
  and `stats.md`, including a per-image SHA-256.
- `sfew2/dataset.py`: `SFEW2Dataset` and `build_dataloader` driven by the manifest,
  returning `-1` labels for the unlabelled test split.
- `sfew2/transforms.py`: default train and eval transforms (224 px, ImageNet statistics).
- `examples/smoke_dataloader.py` plus a pytest suite covering manifest schema, label
  mapping, file-name parsing, distribution drift, zip-slip rejection and batch shapes.
- GitHub Actions workflow running the suite on Python 3.10, 3.11 and 3.12 without
  torch, and on Python 3.12 with torch CPU, so the prepare stage staying torch-free
  and the DataLoader tests are both enforced.
- `NOTICE.md` with the dataset licence terms and citation, plus a badge row in both
  READMEs covering test status, Python version, code licence and dataset terms.

### Fixed

- Frame-name parsing handles movie titles joined with a dash
  (`OceansTwelve-001817760_00000010`) and frames with a double underscore
  (`IAmSam_013827920__00000101`); four files in the corpus use these forms.
- `LICENSE` reduced to plain MIT text so GitHub reports `MIT` instead of `NOASSERTION`.
