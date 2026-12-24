# SFEW 2.0 前処理パイプライン

[English](README.md) | **日本語**

[![tests](https://github.com/WuQiangJP/SFEW2-preprocess/actions/workflows/tests.yml/badge.svg)](https://github.com/WuQiangJP/SFEW2-preprocess/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Dataset: non-commercial](https://img.shields.io/badge/dataset-non--commercial%20research-orange.svg)](NOTICE.md)

SFEW 2.0 の生アーカイブを、検証済みの manifest と、学習ループからそのまま使える
PyTorch の `Dataset` に変換します。画像のコピーは生成しません。manifest は展開済みの
コーパスを指し、リサイズと正規化は transform 側で行います。

**状態:** 動作確認済み。全コーパス（1694 枚）に対して検証済み。GitHub Actions が
Python 3.10 / 3.12 の torch なし環境と、Python 3.12 + torch CPU の環境でテストを
実行します。
**対象範囲:** データ取得、検証、manifest 生成、DataLoader。モデルの学習と評価は
意図的に対象外です。

## コーパスの実測値

本プロジェクトが対象とするアーカイブでの実測値（2026-12-24）:

| split | 枚数 | ラベル |
| --- | --- | --- |
| train | 891 | 7 クラス |
| val | 431 | 7 クラス |
| test | 372 | なし（EmotiW 2015 の主催者が非公開） |
| **合計** | **1694** | |

- すべての画像は **143x181 の RGB PNG** で、実際のリリースのネイティブ解像度です。
- クラス分布は公開されている SFEW 2.0 の数値と完全に一致します
  （train + val = 1322 枚）: angry 255、disgust 75、fear 124、happy 256、
  neutral 228、sad 234、surprise 150。
- `val` 内に **2 組の重複** があります（クリップ `21_001010160` の `Happy` 3 枚が
  バイト単位で同一、`Unstoppable_004406878` の `Surprise` 2 枚が同一）。同一クラス・
  同一 split のため、val の指標がわずかに上がるだけで情報漏洩はありません。不要なら
  manifest から除外してください。
- split 間で共有される画像はありません（`cross-split duplicates: 0`）。
- 通常の `Movie_<9桁>_<8桁>.png` 形式から外れるファイル名が 4 件あります（ダッシュで
  連結された 2 件、二重アンダースコアの 2 件）。パーサはすべて処理し、映画タイトルも
  保持します。

## クイックスタート

```bash
pip install -r requirements.txt

# 1) 取得 + 検証 + 統計
python -m sfew2.prepare --out data/processed --raw-dir data/raw

# 2) ローダーのスモークテスト
python examples/smoke_dataloader.py --manifest data/processed/manifest.csv \
    --data-root data/raw --split train --batch-size 16

# 3) テスト
python -m pytest -q tests/
```

`prepare` は `--zip` を指定しない場合にアーカイブを取得します。手元のアーカイブを
使う場合:

```bash
python -m sfew2.prepare --zip /path/to/datasetsfew.zip --raw-dir data/raw --out data/processed
```

本プロジェクトの構築時点ではミラーへ認証なしでアクセスできましたが、コミュニティに
よるアップロードのため、確実な経路は `--zip` とお考えください。

## prepare ステージの出力

```
data/processed/
├── manifest.csv      # path, split, label, label_id, movie, clip, frame, width, height, sha256
├── class_map.json    # {"classes": [...], "class_to_id": {...}}
├── stats.json        # 枚数、サイズ、重複、参照値との照合
└── stats.md          # stats.json を人間向けに整形したもの
```

`label_id` は `Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise` の固定順（0〜6）
です。test split は `label = ""`、`label_id = -1` になります。

prepare ステージは Pillow だけに依存するため、torch が入っていない環境でも動作します。

## DataLoader の使い方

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

`SFEW2Dataset` は `split="test"`（ラベルは `-1`）と、提出物や誤り分析のためにファイル名が
必要なときの `return_path=True` にも対応しています。リポジトリのルートで実行するか、
`PYTHONPATH` にルートを設定してください。

## 実行結果の実例

```
$ python examples/smoke_dataloader.py --split train --batch-size 16 --batches 2
dataset=891 batches=56 split=train
batch 0: images=(16, 3, 224, 224) dtype=torch.float32 min=-2.118 max=1.684 labels=[3, 6, 5, 4, 1, 4, ...]
...
$ python -m pytest -q tests/
7 passed in 2.00s
```

Python 3.12.16、torch 2.16.0+cpu、torchvision 0.29.2+cpu、Pillow 13.0.0 で確認済みです。

## プロジェクトの取り決め

- `sfew2/prepare.py` は torch 非依存を保つこと。torch を import してよいのは
  `sfew2/dataset.py` と `sfew2/transforms.py` だけです。
- manifest のスキーマは固定です: `path, split, label, label_id, movie, clip, frame,
  width, height, sha256`。下流のコードは `label_id = -1` を「ラベルなし」として
  前提にしています。
- データセットの実体（原本、リサイズ済みコピー、テンソル、アーカイブ）は決して
  リポジトリに入れません。`.gitignore` が `data/`、`*.zip`、画像拡張子を意図的に
  除外しています。
- 既定の実行は、クラス分布が参照値からずれた場合に明確に失敗します。
  `--no-strict` は部分的なコーパス専用です。
- ファイル名の解析は、ダッシュ連結や二重アンダースコアの形式に対応したままにして
  ください。正規表現を変更するときは必ずテストを追加します。

## ライセンス

本リポジトリのコードは MIT ライセンスです（`LICENSE` を参照。GitHub が正しく認識
できるよう、LICENSE は純粋な MIT 本文のままにしています）。このライセンスはコードに
限定されます。SFEW 2.0 データセットは MIT の対象ではなく、本リポジトリでも配布して
いません。また MIT を含むいかなる寛容なライセンスでも再配布できません。

## データのライセンスと再配布

データセットに関する詳細な通知は [`NOTICE.md`](NOTICE.md) にまとめています。要約すると、
SFEW 2.0 は学術・非営利のライセンスで提供されており、著者（Abhinav Dhall、
Roland Goecke、Simon Lucey、Tom Gedeon）の書面による許可がない限り再配布が禁止されて
います。そのため本リポジトリは**コードのみ**を公開しています。`data/`、`*.zip`、画像
ファイルは git の管理外で、データセットの内容は一切コミットしていません。アーカイブは
ご自身で取得し、以下を引用してください:

> A. Dhall, R. Goecke, S. Lucey and T. Gedeon, "Static Facial Expressions in Tough
> Conditions: Data, Evaluation Protocol and Benchmark", ICCV 2011 Workshop BeFIT.

> A. Dhall, O. V. Ramana Murthy, R. Goecke, J. Joshi and T. Gedeon, "Video and Image
> based Emotion Recognition Challenges in the Wild: EmotiW 2015", ICMI 2015.
