# Hand Landmark Detection with MediaPipe

MediaPipe の HandLandmarker (Tasks API) を使用して、カメラ映像からリアルタイムに手のランドマークを検出・描画するアプリケーションです。

## 機能

- 🖐️ **手のランドマーク検出** — 21 点のランドマークをリアルタイムで検出
- 🦴 **骨格描画** — ランドマーク間の接続線を描画
- 👆 **指先の強調表示** — 親指先・人差し指先を大きく表示
- ✋ **両手対応** — 最大 2 つの手を同時に検出
- 🔷 **四角形描画** — 両手検出時、4 つの指先（両手の親指先・人差し指先）を結ぶ四角形を描画
- 🏷️ **左右判定** — 検出された手の左右ラベルを表示

## 必要環境

- Python 3.12+
- Web カメラ

## セットアップ

### 1. リポジトリのクローン

```bash
git clone git@github.com:Sootta/mediapipe.git
cd mediapipe
```

### 2. 仮想環境の作成と有効化

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. 依存パッケージのインストール

```bash
pip install mediapipe opencv-python numpy
```

### 4. モデルファイルのダウンロード

[hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) をプロジェクトルートに配置してください。

```bash
curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## 使い方

```bash
python main.py
```

- カメラに手をかざすとランドマークが描画されます
- **`q`** キーで終了

> **Note (macOS)**
> 初回実行時、ターミナルアプリにカメラ権限を付与する必要があります。
> 「システム設定 → プライバシーとセキュリティ → カメラ」から許可してください。

## ランドマーク構成

各手につき 21 点のランドマークが検出されます。

```
        8   12  16  20
        |   |   |   |
        7   11  15  19
        |   |   |   |
        6   10  14  18
        |   |   |   |
    4   5   9   13  17
    |       |       |
    3       +-------+
    |       |
    2       |
    |       |
    1       |
    |       |
    +---0---+
```

| ID | 部位 |
|----|------|
| 0 | 手首 |
| 1–4 | 親指 |
| 5–8 | 人差し指 |
| 9–12 | 中指 |
| 13–16 | 薬指 |
| 17–20 | 小指 |

## 技術スタック

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) — HandLandmarker (Tasks API)
- [OpenCV](https://opencv.org/) — カメラ入力・映像描画
- [NumPy](https://numpy.org/) — 座標計算
