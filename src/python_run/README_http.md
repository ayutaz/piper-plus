# Piper HTTP Server

FastAPI ベースの HTTP サーバー。`/synthesize` の代わりにルート (`/`) で WAV を返し、
`?streaming=true` で **チャンク転送 (chunked transfer) ストリーミング** にも対応します。

## インストール

`[http]` extras は `fastapi` + `uvicorn[standard]` だけを入れます。v2.0.2 は
ONNX Runtime を基底依存に含めないため、CPU なら `[cpu]`、GPU なら `[gpu]` を
一緒に指定します。

```sh
uv pip install "piper-plus[cpu,http]"
```

`uv add` を使う場合:

```sh
uv add "piper-plus[cpu,http]"
```

GPU は `[cpu,http]` の代わりに `[gpu,http]` を使います。

## 起動

```sh
.venv/bin/python3 -m piper_plus.http_server --model ...
```

`--help` で全オプション一覧。デフォルトは `--host 0.0.0.0 --port 5000`。

## エンドポイント

| メソッド | パス | 用途 |
|--------|------|-----|
| GET / POST | `/` | テキストから WAV を合成して返す |
| GET / POST | `/api/phoneme-timing` | 音素タイミング情報を JSON / TSV で返す |
| GET | `/docs` | Swagger UI (FastAPI 自動生成) |
| GET | `/openapi.json` | OpenAPI 仕様 |

### `/` — 音声合成

#### 通常 (一括) リクエスト

`GET`:

```sh
curl -G --data-urlencode 'text=This is a test.' -o test.wav 'localhost:5000'
```

`POST`:

```sh
curl -X POST -H 'Content-Type: text/plain' \
  --data 'This is a test.' -o test.wav 'localhost:5000'
```

#### ストリーミング (`?streaming=true`)

`Transfer-Encoding: chunked` で WAV を逐次配信します。文単位に音声を生成し、
ヘッダーは「サイズ未確定」用のプレースホルダー (`0xFFFFFFFF`) を埋め込むため、
ブラウザ / `ffmpeg` / 多くの音声プレーヤーでそのまま再生できます。

```sh
# ストリーミングで取得し ffplay で逐次再生
curl -N -X POST -H 'Content-Type: text/plain' \
  --data 'これはストリーミング再生のテストです。次の文も続けて流します。' \
  'http://localhost:5000/?streaming=true' | ffplay -nodisp -autoexit -
```

`streaming` の有効値: `true` / `1` / `yes` / `on` (大文字小文字無視)。

#### SSML入力

`<speak>`で始まる入力はSSMLとして1つのストリーミング音声チャンクにまとめます。
`<break>`は1回ごとに最大60秒に丸めます (合計の上限はありません)。SSMLはUnicode
コードポイント数で100,000まで受け付け、超えると音声レスポンスのヘッダーを送る前に
`400` (`{"error": "..."}`) を返します。負値・非有限値の`<break>`は0ms、非有限値・0以下の
`<prosody rate>`は1.0に正規化し、rateは最大5.0に収めます。`<break time>` と
`<prosody rate>` の数値は `1.5` のような10進表記だけを受け付けます (指数表記や
`inf` は不正値として扱います。規則は `docs/spec/ssml-contract.toml`)。壊れたXMLは既存の
parser規則に従ってタグを除いた表示可能なテキストとして読み上げます。空の
`<speak></speak>`は音素ノイズを生成しません。
各テキストは `length_scale × rate` で短文用のパディングなしに合成し、`<break>` は
`round(sample_rate × ms / 1000)` サンプル (偶数丸め) の無音にします。何か出力があれば
最後に `sentence_silence` 秒 (`round(sentence_silence × sample_rate)` サンプル) の無音を
1回足します (`docs/spec/ssml-contract.toml` の `[synthesis]`)。

#### `/` のクエリパラメータ

| パラメータ | 型 | 説明 |
|-----------|----|------|
| `text` | string | 合成対象テキスト (`POST` 時はリクエストボディでも可) |
| `language` | string | 言語コード (`ja`, `en`, `zh`, `ko`, `es`, `fr`, `pt`, `sv`) |
| `language_id` | int | 数値の言語 ID (`language` より優先) |
| `streaming` | bool | `true` でチャンク転送 (デフォルト: `false`) |

`POST /` は `text/plain` の本文をテキストとして受け取ります。JSON body を
送る場合は、サーバーが受け付ける `text`、`speaker_id`、および
`speaker_embedding`（モデル互換の float32 配列）のフィールドを使用してください。
`speaker_embedding` の長さは、読み込んだモデルの `speaker_embedding` 入力の幅
(グラフの値、動的なら config.json の `speaker_embedding_dim`) と一致する必要があり、
違うと 400 (`piper-plus: speaker_embedding: wrong-dim`) を返します。
`--noise-scale` / `--length-scale` / `--noise-w` を起動時に指定しなければ、
モデル設定の `inference` 節の値 (無ければ 0.4 / 1.0 / 0.5) で合成します。

#### `/api/phoneme-timing` のクエリパラメータ

| パラメータ | 型 | 説明 |
|-----------|----|------|
| `text` | string | 音素化対象テキスト (`POST` 時はリクエストボディでも可) |
| `language` | string | 言語コード (`ja`, `en`, `zh`, `ko`, `es`, `fr`, `pt`, `sv`) |
| `language_id` | int | 数値の言語 ID (`language` より優先) |
| `format` | string | `json` (デフォルト) または `tsv` |

### `/api/phoneme-timing` — 音素タイミング

```sh
# JSON
curl 'http://localhost:5000/api/phoneme-timing?text=Hello&format=json'

# TSV
curl 'http://localhost:5000/api/phoneme-timing?text=Hello&format=tsv'

# POST + 日本語
curl -X POST 'http://localhost:5000/api/phoneme-timing?language=ja&format=json' \
  -d 'こんにちは'
```

`200 OK` で JSON または TSV を返します。モデルが duration 出力を持たない場合は
`400 Bad Request` (`{"error": "Model does not support duration output"}`) を返します。

## v1.11 以前 (Flask) からの互換性

v1.12.0 で HTTP サーバーは Flask から FastAPI に移行しましたが、URL / クエリパラメータは互換です:

- `GET/POST /` で WAV を返す挙動は変更なし
- `/api/phoneme-timing` のレスポンス形状も同一
- 追加: `?streaming=true` クエリ
- 追加: `/docs` (Swagger UI), `/openapi.json`
