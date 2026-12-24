# Dataset notice

This repository contains **code only**. It does not distribute the SFEW 2.0
dataset, nor any resized, re-encoded or tensorised copy of it.

## Upstream dataset

SFEW 2.0 (Static Facial Expressions in the Wild) was built by Abhinav Dhall,
Roland Goecke, Simon Lucey and Tom Gedeon, and served as the benchmark of the
image based sub-challenge at EmotiW 2015 (ACM ICMI).

## Licence terms

- Academic, non-commercial, not-for-profit use only.
- Redistribution, republishing or dissemination, in whole or in part, is not
  permitted without prior written approval from the licensors.
- The labels of the test split have never been published; only the train and
  validation labels are public.
- The MIT licence in `LICENSE` covers the code in this repository and does not
  extend to the dataset.

## How to obtain the data

Request it from the authors, or use an archive you already hold:

```bash
python -m sfew2.prepare --zip /path/to/archive.zip --raw-dir data/raw --out data/processed
```

`README.md` describes the full pipeline and the checks it performs.

## Citation

> A. Dhall, R. Goecke, S. Lucey and T. Gedeon, "Static Facial Expressions in
> Tough Conditions: Data, Evaluation Protocol and Benchmark", ICCV 2011 Workshop
> BeFIT.

> A. Dhall, O. V. Ramana Murthy, R. Goecke, J. Joshi and T. Gedeon, "Video and
> Image based Emotion Recognition Challenges in the Wild: EmotiW 2015", ICMI 2015.
