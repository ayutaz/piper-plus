# piper-plus Docker Environments

piper-plus の Docker 環境一式です。Python 推論 (CUDA / CPU)・学習、WebUI、Wyoming、C++ 推論・開発、Go の各イメージを提供します。

このソースからビルドするPython推論イメージは、英語バックエンドを許諾文付きで同梱し、外部 `g2p-en` とGPLの `Distance` への依存を除去しています。espeak-ng / piper-phonemize に依存せず、同梱G2P（Apache-2.0、一部MIT）と pyopenjtalk-plus を使用します。既存の公開イメージには修正が遡って反映されないため、[移行手順](../docs/migration/python-g2p-license.md)を参照してください。

依存管理は全イメージで **uv** に統一されています。Python 推論イメージは
`src/python/pyproject.toml` の extras を使い、WebUI の追加依存は
`src/python_run/requirements_webui.txt` から uv でインストールします。gradio は
`pillow<13` を宣言しているため、`src/python_run/overrides_webui.txt` で Pillow を
13.0.0 以上に上書きします ([設計](../docs/design/pillow-13-override-2026-10-24.md))。

## 利用可能な環境

| イメージ | Dockerfile | ベースイメージ | 用途 | GPU |
|---------|-----------|---------------|------|-----|
| Python 推論 | `docker/python-inference/Dockerfile` | `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04` | ONNX モデルによる CPU/GPU 推論 | GPU 対応（CPU/GPU 両対応） |
| Python 推論 (CPU) | `docker/python-inference/Dockerfile.cpu` | `python:3.13-slim-trixie` | ONNX モデルによる CPU 推論 (arm64+amd64) | 不要 |
| Python 学習 | `docker/python-train/Dockerfile` | `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` | モデル学習 (multi-stage) | 必要 |
| WebUI | `docker/webui/Dockerfile` | `python:3.13.13-slim-trixie` | Gradio ベースの Web インターフェース | 不要 |
| C++ 推論 | `docker/cpp-inference/Dockerfile` | `ubuntu:24.04` (CPU専用, multi-stage) | C++ バイナリによる CPU 推論 | 不要 |
| C++ 開発 | `docker/cpp-dev/Dockerfile` | `ubuntu:24.04` (CPU専用) | C++ ビルド・デバッグ環境 | 不要 |
| Wyoming | `docker/wyoming/Dockerfile` | `python:3.13.13-slim-trixie` (multi-stage) | Home Assistant Wyoming Protocol TTS | 不要 |
| Go | `src/go/docker/Dockerfile` | `golang:1.26 -> debian:trixie-slim` (multi-stage, multi-arch amd64/arm64) | HTTP API サーバー + CLI (piper-plus-go), `serve` サブコマンド対応 | 不要 |

ルートの `Dockerfile` は C++ バイナリビルド用の multi-stage ビルドです。CI では Linux ARM64 リリースアーカイブ (`piper-plus-cpp-linux-arm64.tar.gz`、`_build-linux-arm64.yml`) と ARM64 多言語テスト (`test-arm64-multilingual.yml`) だけが使います。arm64 は glibc 2.31 互換のため `debian:bullseye`、それ以外のアーキテクチャは `debian:trixie` をベースにします。eSpeak NG / piper-phonemize はインストールせず、`/build/install` にそれらのファイルが残るとビルドを失敗させます (`scripts/check_no_espeak_artifacts.py`)。ccache によるビルドキャッシュ、アーキテクチャ別の最適化フラグ、ARM64 クロスコンパイルツールチェインを内蔵しています。

## クイックスタート

全てのビルドコマンドは **プロジェクトルートディレクトリ** から実行してください。

```bash
# Python 推論 (GPU/CPU)
docker build -t piper-inference -f docker/python-inference/Dockerfile .

# Python 学習 (GPU)
docker build -t piper-train -f docker/python-train/Dockerfile .

# WebUI (Gradio)
docker build -t piper-webui -f docker/webui/Dockerfile .

# C++ 推論 (CPU)
docker build -t piper-cpp -f docker/cpp-inference/Dockerfile .

# C++ 開発環境
docker build -t piper-cpp-dev -f docker/cpp-dev/Dockerfile .

# Wyoming Protocol (Home Assistant TTS)
docker build -t wyoming-piper-plus -f docker/wyoming/Dockerfile .

# Go (HTTP API + CLI)
docker build -t piper-plus-go -f src/go/docker/Dockerfile .
```

## Python 推論

CPU/GPU 両対応の推論イメージです。`--device` オプションで実行デバイスを選択できます（`auto`/`cpu`/`gpu`）。依存は `src/python/pyproject.toml` の `[inference-gpu]` extras（onnxruntime-gpu 含む）でインストールされます。CPU のみの環境では `[inference]` extras も利用可能です。

### ビルド

```bash
docker build -t piper-inference -f docker/python-inference/Dockerfile .
```

### コマンドライン推論

GPU で推論する場合は `--gpus all` と `--device gpu` を指定します。

```bash
docker run --rm --gpus all \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/output:/app/output \
  piper-inference \
  python -m piper_train.infer_onnx \
    --model /app/models/model.onnx \
    --config /app/models/config.json \
    --output-dir /app/output \
    --text "こんにちは、今日は良い天気ですね。" \
    --speaker-id 0 \
    --device gpu
```

CPU で推論する場合（デフォルト: `auto`）:

```bash
docker run --rm \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/output:/app/output \
  piper-inference \
  python -m piper_train.infer_onnx \
    --model /app/models/model.onnx \
    --config /app/models/config.json \
    --output-dir /app/output \
    --text "こんにちは、今日は良い天気ですね。" \
    --speaker-id 0 \
    --device cpu
```

英語モデルの場合は `--language en` を追加してください。

```bash
docker run --rm \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/output:/app/output \
  piper-inference \
  python -m piper_train.infer_onnx \
    --model /app/models/en_model.onnx \
    --config /app/models/en_model.onnx.json \
    --output-dir /app/output \
    --text "Hello, how are you today?" \
    --language en
```

### API サーバー起動

```bash
docker run -d \
  --name piper-api \
  -v $(pwd)/models:/app/models:ro \
  -p 8000:8000 \
  piper-inference \
  python /app/inference.py --server --model /app/models/model.onnx
```

ポート 8000 (FastAPI) でリクエストを受け付けます。

#### OpenAI 互換 API

`/v1/audio/speech` エンドポイントで OpenAI 互換の TTS API を提供します。

```bash
# curl での使用例
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "こんにちは", "language": "ja"}' \
  -o output.wav

# OpenAI Python クライアント
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
response = client.audio.speech.create(model="piper-plus", input="こんにちは", voice="default")
response.stream_to_file("output.wav")
```

対応エンドポイント:

- `POST /v1/audio/speech` — 音声合成 (OpenAI 互換。`"stream": true` でチャンク転送)
- `GET /v1/models` — モデル一覧
- `GET /v1/audio/speech/languages` — 対応言語一覧
- `GET /synthesize` — クエリ (`text`, `language`, `speaker_id`, `noise_scale`, `length_scale`, `noise_w`) で WAV を返す
- `POST /api/phoneme-timing` — JSON body (`text`, `language` など) から音素タイミングを返す
- `GET /health` — ヘルスチェック (`{"status": "healthy"}`)。認証とレート制限の対象外

> **Note:** `response_format` は `wav` のみ対応。

`/v1/audio/speech` (通常と `"stream": true`) と `GET /synthesize` は、`<speak>` で
始まる入力 (先頭の空白可、`<speak` の直後は空白か `>`) を SSML として扱い、Python
ランタイムと同じ規則で合成します。タグは読み上げません。

- 各テキストは `length_scale × <prosody rate>` で合成します (短文用のパディングはしません)。
- `<break>` は `round(sample_rate × ms / 1000)` サンプルの無音になります (偶数丸め、1 回ごとに最大 60 秒)。
- 何か出力があれば、最後に 0.2 秒 (`round(0.2 × sample_rate)` サンプル) の無音を 1 回足します。
- `"stream": true` でも SSML 全体を 1 つのチャンクで返します。
- 100,000 コードポイントを超える SSML は、音声を送る前に `400` を返します。

規則は `docs/spec/ssml-contract.toml` の `[synthesis]` を参照してください。

API サーバーは次の環境変数で認証とレート制限を設定できます。

| 変数名 | 既定値 | 説明 |
|--------|--------|------|
| `PIPER_PLUS_API_KEYS` | (未設定) | カンマ区切りの API キー。設定すると `/synthesize` と `/v1/*` に `Authorization: Bearer <key>` が必要。未設定なら認証なし |
| `PIPER_PLUS_RATE_LIMIT_ENABLED` | `true` | IP ごとのレート制限を有効にする |
| `PIPER_PLUS_RATE_LIMIT_SPEECH` | `30/minute` | 合成系エンドポイントの上限 |
| `PIPER_PLUS_RATE_LIMIT_LIGHT` | `600/minute` | `/v1/models` などメタデータ系の上限 |
| `PIPER_PLUS_WEBUI` | (未設定) | `1` / `true` で API サーバーの代わりに Gradio WebUI を起動 |

## Python 学習

NVIDIA GPU を使用してモデルを学習するためのイメージです。ビルド時に
`piper-plus-g2p` をソースから導入し、その後 `src/python/pyproject.toml` の
`[train]` extras で `piper_train` をインストールします。Multi-stage ビルドに
よりランタイムイメージのサイズを削減しています。

### ビルド

```bash
docker build -t piper-train -f docker/python-train/Dockerfile .
```

### GPU 学習

```bash
docker run -it --gpus all \
  -v $(pwd)/datasets:/workspace/datasets \
  -v $(pwd)/checkpoints:/workspace/checkpoints \
  -p 6006:6006 \
  piper-train
```

コンテナ内で学習を開始します。

```bash
python -m piper_train \
  --dataset-dir /workspace/datasets/my_dataset \
  --accelerator gpu --devices 1 --precision 16-mixed \
  --max_epochs 200 --batch-size 16 \
  --quality medium
```

マルチスピーカーモデルの場合は `--samples-per-speaker` を追加してください。

```bash
python -m piper_train \
  --dataset-dir /workspace/datasets/my_dataset \
  --prosody-dim 16 \
  --accelerator gpu --devices 1 --precision 16-mixed \
  --max_epochs 200 --batch-size 16 --samples-per-speaker 4 \
  --quality medium \
  --base_lr 2e-4 --disable_auto_lr_scaling \
  --ema-decay 0.9995
```

### TensorBoard

学習中のメトリクスは TensorBoard で確認できます。

```bash
# コンテナ内で TensorBoard を起動
tensorboard --logdir /workspace/checkpoints --host 0.0.0.0 --port 6006
```

ブラウザから `http://localhost:6006` にアクセスしてください。

### ONNX 変換

学習完了後、コンテナ内でチェックポイントを ONNX に変換します。

```bash
CUDA_VISIBLE_DEVICES="" python -m piper_train.export_onnx \
  /workspace/checkpoints/lightning_logs/version_0/checkpoints/last.ckpt \
  /workspace/checkpoints/model.onnx
```

デフォルトのエクスポートでは stochastic モードと EMA が自動的に有効化されるため、通常はオプション指定不要です（上記コマンドを推奨）。deterministic なエクスポートが必要な場合（デバッグ用）は `--no-stochastic` を追加してください。

```bash
CUDA_VISIBLE_DEVICES="" python -m piper_train.export_onnx \
  --no-stochastic \
  /workspace/checkpoints/lightning_logs/version_0/checkpoints/last.ckpt \
  /workspace/checkpoints/model.onnx
```

## WebUI

Gradio ベースの Web インターフェースです。ブラウザから音声合成を試すことができます。

### docker-compose で起動 (推奨)

```bash
# モデルディレクトリを指定して起動
MODELS_DIR=/path/to/models OUTPUT_DIR=/path/to/output \
  docker compose -f docker/webui/docker-compose.yml up
```

環境変数を省略した場合、`./models` と `./output` がデフォルトで使用されます。

### 手動起動

```bash
# ビルド
docker build -t piper-webui -f docker/webui/Dockerfile .

# 起動
docker run -p 7860:7860 \
  -v $(pwd)/models:/models:ro \
  -v $(pwd)/output:/output \
  piper-webui
```

ブラウザから `http://localhost:7860` にアクセスしてください。

## C++ 推論

C++ バイナリ (`piper-plus`) による CPU 推論環境です。CMake ExternalProject で必要な依存関係（ONNX Runtime と OpenJTalk のみ、espeak-ng 不使用）を自動ビルドし、ランタイムステージにコピーする multi-stage ビルドです。GPU は不要で、CPU のみで高速に推論を実行できます。

### ビルド

```bash
docker build -t piper-cpp -f docker/cpp-inference/Dockerfile .
```

### 推論

```bash
docker run --rm \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/output:/app/output \
  piper-cpp \
  bash -c 'echo "Hello world" | piper-plus --model /app/models/model.onnx --output_file /app/output/output.wav'
```

日本語モデルの場合:

```bash
docker run --rm \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/output:/app/output \
  piper-cpp \
  bash -c 'echo "こんにちは" | piper-plus --model /app/models/model.onnx --output_file /app/output/output.wav'
```

### モデル指定

C++ イメージではモデルを CLI の `--model` で明示してください。`MODEL_PATH` を
設定して別の実行ファイルへ渡す旧 entrypoint の例はサポートされていません。

```bash
docker run --rm \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/output:/app/output \
  piper-cpp \
  bash -c 'echo "こんにちは" | piper-plus --model /app/models/model.onnx --output_file /app/output/output.wav'
```

## C++ 開発環境

CMake、Ninja、clang、gdb、valgrind 等の開発ツールを含むフル装備の CPU 開発環境です。ccache によるビルドキャッシュをサポートします。

### ビルド

```bash
docker build -t piper-cpp-dev -f docker/cpp-dev/Dockerfile .
```

### インタラクティブ開発

```bash
# ccache ボリュームの作成 (初回のみ)
docker volume create piper-ccache

# コンテナ起動
docker run -it \
  -v $(pwd):/workspace \
  -v piper-ccache:/workspace/.ccache \
  piper-cpp-dev
```

### build.sh によるビルド

コンテナ内にはビルドスクリプト `/workspace/build.sh` が用意されています。

```bash
# Release ビルド (デフォルト)
./build.sh

# Debug ビルド
BUILD_TYPE=Debug ./build.sh

# ビルド + テスト実行
RUN_TESTS=1 ./build.sh

# カバレッジレポート生成
COVERAGE=1 ./build.sh
```

| 環境変数 | デフォルト | 説明 |
|----------|----------|------|
| `BUILD_TYPE` | `Release` | CMake ビルドタイプ (`Release` / `Debug`) |
| `RUN_TESTS` | 未設定 | `1` に設定するとビルド後に `ctest` を実行 |
| `COVERAGE` | 未設定 | `1` に設定すると `gcovr` でカバレッジレポートを生成 |

## Go

Go 製の HTTP API サーバーおよび CLI ツールです。Docker イメージ名は `piper-plus-go`、コンテナ内の CLI コマンドは `piper-plus` です。ONNX モデルを使用した音声合成を HTTP API またはコマンドラインから実行できます。Debian ベースのマルチステージビルドで、OpenJTalk (日本語G2P) を静的リンクし、ONNX Runtime v1.24.4 をバンドルしています。

### ビルド

```bash
docker build -t piper-plus-go -f src/go/docker/Dockerfile .
```

### CLI モード

```bash
docker run --rm \
  -v $(pwd)/models:/models:ro \
  -v $(pwd)/output:/output \
  piper-plus-go \
  -m /models/model.onnx -t "こんにちは" -f /output/output.wav
```

### HTTP サーバーモード

```bash
docker run -d \
  --name piper-go-api \
  -v $(pwd)/models:/models:ro \
  -p 8080:8080 \
  piper-plus-go \
  serve -m /models/model.onnx --addr :8080
```

テスト:

```bash
curl "http://localhost:8080/synthesize?text=Hello&lang=en" -o output.wav
curl http://localhost:8080/health
curl http://localhost:8080/info
```

## ボリュームマウント

### Python 推論

| コンテナパス | 用途 | マウントモード |
|-------------|------|--------------|
| `/app/models` | ONNX モデルと config.json | 読み取り専用 (`:ro`) |
| `/app/output` | 生成された音声ファイル | 読み書き |

### Python 学習

| コンテナパス | 用途 | マウントモード |
|-------------|------|--------------|
| `/workspace/datasets` | 学習データセット | 読み取り専用 (`:ro`) 推奨 |
| `/workspace/checkpoints` | チェックポイント・ログ | 読み書き |

### WebUI

| コンテナパス | 用途 | マウントモード |
|-------------|------|--------------|
| `/models` | ONNX モデル | 読み取り専用 (`:ro`) |
| `/output` | 生成された音声ファイル | 読み書き |

### C++ 推論

| コンテナパス | 用途 | マウントモード |
|-------------|------|--------------|
| `/app/models` | モデルファイル | 読み取り専用 (`:ro`) |
| `/app/output` | 出力ファイル | 読み書き |

### C++ 開発

| コンテナパス | 用途 | マウントモード |
|-------------|------|--------------|
| `/workspace` | ソースコード | 読み書き |
| `/workspace/.ccache` | ビルドキャッシュ (named volume 推奨) | 読み書き |

## ポート

| イメージ | ポート | プロトコル |
|---------|-------|----------|
| Python 推論 | 8000 | FastAPI |
| Python 学習 | 6006 | TensorBoard |
| Python 学習 | 8888 | Jupyter 用に EXPOSE のみ (Jupyter 本体は未導入) |
| WebUI | 7860 | Gradio |

## GPU 対応

Python 学習イメージと Python 推論イメージは NVIDIA GPU を使用できます。Python 推論イメージは GPU なし（CPU のみ）でも動作します。C++ イメージ（推論・開発）は CPU 専用です。

### 前提条件

- NVIDIA Driver >= 525.60.13
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Docker >= 19.03

### GPU の指定

```bash
# 全 GPU を使用
docker run --gpus all ...

# 特定の GPU を使用
docker run --gpus '"device=0,1"' ...

# 単一 GPU
docker run --gpus '"device=0"' ...
```

### CPU のみで実行

Python 推論イメージと WebUI は GPU なしでも動作します。`--gpus` フラグなしで起動してください。Python 推論イメージでは `--device cpu` を指定するか、デフォルトの `auto` で自動検出されます。

## 環境変数

| 変数名 | 対象イメージ | 説明 |
|--------|------------|------|
| `WANDB_API_KEY` | Python 学習 | Weights & Biases API キー |
| `NVIDIA_VISIBLE_DEVICES` | Python 学習 | GPU デバイス選択 |
| `GRADIO_SERVER_NAME` | WebUI | サーバーバインドアドレス (デフォルト: `0.0.0.0`) |
| `GRADIO_SERVER_PORT` | WebUI | サーバーポート (デフォルト: `7860`) |
| `CUDA_VISIBLE_DEVICES` | Python 学習 | CUDA デバイス選択 (ONNX 変換時は `""` を指定) |
| `BUILD_TYPE` | C++ 開発 | CMake ビルドタイプ (デフォルト: `Release`) |
| `RUN_TESTS` | C++ 開発 | `1` でビルド後にテスト実行 |
| `COVERAGE` | C++ 開発 | `1` でカバレッジレポート生成 |
| `PYTHONUNBUFFERED` | 全 Python イメージ | Python 出力バッファリング無効 (デフォルト: `1`) |

## CI/CD (ghcr.io)

GitHub Actions で全イメージが自動ビルドされ、GitHub Container Registry (`ghcr.io`) にプッシュされます。

### イメージの pull

ローカルでビルドせずに、CI でビルド済みのイメージを直接利用できます。

```bash
# Python 推論
docker pull ghcr.io/ayutaz/piper-plus/python-inference:dev

# Python 学習
docker pull ghcr.io/ayutaz/piper-plus/python-train:dev

# WebUI
docker pull ghcr.io/ayutaz/piper-plus/webui:dev

# C++ 推論
docker pull ghcr.io/ayutaz/piper-plus/cpp-inference:dev

# C++ 開発
docker pull ghcr.io/ayutaz/piper-plus/cpp-dev:dev

# Python 推論 (CPU 版、arm64 / amd64)
docker pull ghcr.io/ayutaz/piper-plus/python-inference:dev-cpu

# Wyoming (Home Assistant)
docker pull ghcr.io/ayutaz/piper-plus/wyoming:dev
```

タグには `dev` (最新の dev ブランチ)、`docker-v*` タグから作るバージョン (`docker-v2.0.2` なら `2.0.2`)、コミット SHA (`sha-<短縮SHA>`) が使用できます。Python 推論の CPU 版は同じタグに `-cpu` を付けます (`dev-cpu`、`2.0.2-cpu` など)。

### ビルドトリガー

dev への push では、以下のパスが変更されると自動ビルドが実行されます。

- `docker/**`
- `Dockerfile`
- `src/python/**`
- `pyproject.toml`
- `CMakeLists.txt`
- C++ 推論イメージが取り込む `src/cpp/**`、`cmake/**` など (このときは C++ 推論イメージだけを作り直す)

PR では、イメージごとに、そのイメージが取り込むファイルか PR の検査が読むファイルが変わったときだけビルドします (`src/cpp/**` だけ、Python のテストだけの変更ではビルドしません)。詳しくは [docs/ci/pr-vs-dev-matrix.md](../docs/ci/pr-vs-dev-matrix.md) を参照してください。

手動トリガー (`workflow_dispatch`) にも対応しています。

### テスト

PR では、イメージをビルドしたジョブの中でそのイメージを docker に読み込み、続けて中身を検査します。

- `docker-build.yml` の `build-python-inference` — インポート、OpenAI 互換 API、WebUI、日本語・英語の推論、config の自動検出とフォールバック、推論の回帰テスト (`.github/actions/docker-inference-regression`)
- `docker-build.yml` の `build-python-train` — インポート、NLTK データ、英語 G2P
- `docker-build.yml` の `build-cpp-inference (amd64)` — `piper-plus --version`、推論と config の扱い
- `docker-build.yml` の `build-webui` — コンテナの起動、日本語・英語の推論

C++ の単体テストは `ci.yml` の `cpp-tests` が回します (`docker/cpp-inference/Dockerfile.test` をビルドする CI のジョブはありません)。

Trivy の脆弱性スキャンも、同じジョブがビルドしたイメージに対して行います (PR では読み込んだイメージ、dev では公開したダイジェスト)。対象は `python-inference` と `cpp-dev` で、SARIF のアップロードと CRITICAL での失敗は `trivy-image-scan` ジョブが行います。`trivy-container-scan.yml` は、週 1 回の schedule と手動実行のときだけ、イメージを新しくビルドしてスキャンします。

## トラブルシューティング

### CUDA Out of Memory (OOM)

GPU メモリ不足の場合は以下を試してください。

- `--batch-size` を小さくする (例: 16 -> 8)
- `--precision 16-mixed` を指定して FP16 学習を有効化する (デフォルトで有効)
- マルチ GPU の場合は NCCL 環境変数を設定する

```bash
docker run -it --gpus all \
  -e NCCL_DEBUG=WARN \
  -e NCCL_P2P_DISABLE=1 \
  -e NCCL_IB_DISABLE=1 \
  piper-train
```

### マウントボリュームの権限エラー

コンテナ内でファイルの読み書きができない場合は、ホスト側のユーザー ID を指定してください。

```bash
docker run -it --user $(id -u):$(id -g) \
  -v $(pwd)/output:/app/output \
  piper-inference ...
```

### ビルドエラー

- ビルドキャッシュが原因の場合は `--no-cache` を追加してください。

```bash
docker build --no-cache -t piper-inference -f docker/python-inference/Dockerfile .
```

- Python 学習イメージで CUDA バージョンの不一致が疑われる場合は `nvidia-smi` でドライバーバージョンを確認してください。

### コンテナが起動しない

ヘルスチェックの状態を確認してください。

```bash
docker inspect --format='{{json .State.Health}}' <container_id>
```

### Python 推論で「モジュールが見つからない」エラー

Python 推論イメージは `[inference-gpu]` extras（CPU イメージは `[inference]`）をインストールしています。学習関連のモジュール (`pytorch_lightning`, `wandb` 等) は含まれません。推論には `piper_train.infer_onnx` を使用してください。
