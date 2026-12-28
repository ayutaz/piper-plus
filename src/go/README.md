# Piper Plus Go Bindings

## Overview / 概要

Go 1.26+ bindings for [Piper Plus](https://github.com/ayutaz/piper-plus) neural text-to-speech synthesis.
Built on the VITS architecture, these bindings provide idiomatic Go access to high-quality multilingual TTS
with ONNX Runtime inference via [yalue/onnxruntime_go](https://github.com/yalue/onnxruntime_go).

**Supported languages (対応言語):** Japanese (JA), English (EN), Chinese (ZH), Korean (KO), Spanish (ES), French (FR), Portuguese (PT), Swedish (SV)

**Key features:**

- Text-to-speech with automatic phonemization for 8 languages (ja, en, zh, ko, es, fr, pt-BR / pt-PT, sv)
- Streaming synthesis with sentence-level chunking (terminator-based splitter shared with Python / Rust runtimes)
- GPU acceleration: CUDA, CoreML, DirectML, TensorRT (with automatic fallback to CPU)
- Built-in HTTP API server
- Session pooling for concurrent synthesis (`VoicePool`)
- Phoneme timing extraction (JSON / TSV / SRT)
- **SSML basic profile** — `<speak>`, `<break>`, `<prosody rate>` via `piperplus/ssml` (W3C SSML subset, shared canonical with the Rust `piper-plus-g2p::ssml` mirror)
- **Voice cloning** — `--reference-audio` + `--speaker-encoder-model` can supply a model-compatible `speaker_embedding`. The embedding dimension is read from the ONNX model; public zs-v1 uses CAM++ 192-dim embeddings, while legacy models may use ECAPA-TDNN 256-dim embeddings. The width is resolved when the voice is loaded: the model's static width, checked against config.json's optional `speaker_embedding_dim`; a model with a dynamic width needs that key (`piper-plus: speaker_embedding: dim-unknown` otherwise), a value that is not a positive JSON integer (`0`, `192.5`, `"192"`, `true`) fails with `invalid-config-dim`, and an embedding of another width given to the library fails with `wrong-dim` (the CLI pads a `--speaker-embedding` file with zeros or truncates it to a zero-shot model's width, with a warning). CI run `38189966578` reports six-runtime inference from shared Python phoneme IDs; native G2P and listening quality were excluded, and quality approval remains false. The published reference-conditioned Python example was separately verified with PyPI `piper-plus==2.0.0`.
- Short-text strategies A/B/C (silence padding, dynamic scales, SSML `<break>` auto-injection)
- ORT warmup: two dummy inferences after loading, as in the other runtimes (skip with `--no-warmup`, `WithNoWarmup()` or `PIPER_PLUS_DISABLE_WARMUP=1`). No `.opt.onnx` optimized-model cache yet: every load optimizes the model again (deferred, like C++ and WASM; see `docs/spec/ort-session-contract.toml`)
- ZH-EN code-switching loanword dispatch (byte-for-byte in sync with the canonical Python `zh_en_loanword.json` and the 9 other runtime mirrors)
- Model management with automatic download and caching
- Direct phoneme ID input via JSONL
- WAV output with peak normalization

## Requirements / 必要要件

- **Go 1.26+**
- **ONNX Runtime shared library** (see the [official ONNX Runtime installation guidance](https://onnxruntime.ai/docs/install/))
  - Linux: `libonnxruntime.so`
  - macOS: `libonnxruntime.dylib`
  - Windows: `onnxruntime.dll`
- Set the `ONNX_RUNTIME_SHARED_LIBRARY_PATH` environment variable, or pass the path to `piperplus.Init()`

## Installation / インストール

```bash
go get github.com/ayutaz/piper-plus/src/go@latest
```

### G2P Only (Standalone) / G2Pのみ使用する場合

Phonemization (G2P) だけを使用したい場合は、TTS エンジン全体をインストールせずに `phonemize` スタンドアロンモジュールのみ取得できます:

```bash
go get github.com/ayutaz/piper-plus/src/go/phonemize@latest
```

詳細は [`phonemize/README.md`](phonemize/README.md) を参照してください。

## Quick Start / クイックスタート

```go
package main

import (
    "context"
    "log"
    "os"

    "github.com/ayutaz/piper-plus/src/go/piperplus"
)

func main() {
    // Initialize ONNX Runtime (uses ONNX_RUNTIME_SHARED_LIBRARY_PATH env var).
    if err := piperplus.Init(""); err != nil {
        log.Fatal(err)
    }
    defer piperplus.Shutdown()

    // Load a voice model. Config is auto-detected from model.onnx.json or config.json.
    voice, err := piperplus.LoadVoice(context.Background(), "model.onnx")
    if err != nil {
        log.Fatal(err)
    }
    defer voice.Close()

    // Synthesize text to speech.
    result, err := voice.Synthesize(context.Background(), "Hello, world!",
        piperplus.WithLanguage("en"),
    )
    if err != nil {
        log.Fatal(err)
    }

    // Write WAV output.
    f, _ := os.Create("output.wav")
    defer f.Close()
    result.WriteTo(f)
}
```

### Multilingual example / 多言語の例

```go
// Japanese
result, _ := voice.Synthesize(ctx, "こんにちは、今日は良い天気ですね。",
    piperplus.WithLanguage("ja"))

// Chinese
result, _ := voice.Synthesize(ctx, "你好，今天天气很好。",
    piperplus.WithLanguage("zh"))

// Spanish
result, _ := voice.Synthesize(ctx, "Hola, como estas hoy?",
    piperplus.WithLanguage("es"))

// Swedish
result, _ := voice.Synthesize(ctx, "Hej, hur mår du idag?",
    piperplus.WithLanguage("sv"))
```

## CLI Usage / CLIの使い方

### Install the CLI

```bash
go install github.com/ayutaz/piper-plus/src/go/cmd/piper-plus@latest
```

### Text mode

```bash
piper-plus -m model.onnx -t "Hello world" -f output.wav
```

Plain text is synthesized one sentence at a time by `Voice.Synthesize`
(the same splitter as `--streaming`), and every sentence, the last
included, ends with `--sentence-silence`; the CLI writes that audio as it
is. A `{"phoneme_ids": ...}` JSONL entry is one utterance followed by
`--sentence-silence`.

### JSONL from stdin

```bash
echo '{"text":"Hello","language":"en"}' | piper-plus -m model.onnx -d output/
```

### Batch mode (one line per utterance)

```bash
piper-plus -m model.onnx --batch input.txt -d output/
```

### Streaming (sentence by sentence, raw PCM to stdout)

```bash
piper-plus -m model.onnx -t "First sentence. Second sentence." --streaming | aplay -r 22050 -f S16_LE
```

`--streaming` splits the text into sentences and synthesizes them one at a
time with `Voice.SynthesizeStream`; each sentence is written to stdout as raw
PCM int16 little-endian mono (no WAV header), followed by `--sentence-silence`,
before the next sentence is synthesized. `--output-raw` writes the same format
after the whole input is synthesized (still sentence by sentence, as without
it); given together, `--streaming` wins. In `--batch` / JSONL input, a text line or `{"text": ...}` entry is
streamed by sentence and a `{"phoneme_ids": ...}` entry is written whole as
one chunk followed by `--sentence-silence`. SSML input (`<speak>...`) is one
chunk, synthesized by the same SSML path as without `--streaming`. Blank text
writes nothing and is not an error. `--streaming` cannot be combined with an
explicit `--output-file`, `--output-dir` or `--output-timing`; the CLI stops
before loading the model with `--streaming cannot be combined with --<flag>`
(the default `--output-dir` is not a reason to stop). Before #1089,
`--streaming` was the same as `--output-raw`.

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `-m, --model` | `$PIPER_PLUS_DEFAULT_MODEL` | ONNX model file, catalog name (`tsukuyomi`, `css10`, `base`, a catalog key or a repo ID such as `ayousanz/piper-plus-tsukuyomi-chan`; downloaded into `--model-dir` when not cached), or the name of a model already in the cache |
| `-c, --config` | auto-detected | Path to config.json |
| `-t, --text` | | Text to synthesize (one sentence at a time) |
| `--language` | | Language code (ja, en, zh, ko, es, fr, pt, pt-PT, sv) |
| `-s, --speaker` | `0` | Speaker ID for multi-speaker models. May be given with `--reference-audio` / `--speaker-embedding`: a model with a `sid` input gets the id and the embedding goes beside it. A negative id, and one >= config.json's `num_speakers` when that is above 1, stops with `piper-plus: speaker_id: out-of-range` before inference. A JSONL line's `speaker_id` wins over the flag |
| `-f, --output-file` | | Output WAV path (`-` for stdout) |
| `-d, --output-dir` | `.` | Output directory for generated files |
| `--noise-scale` | config `inference.noise_scale`, else `0.4` | Generation noise scale, in `[0, 5]` (0 = deterministic). A given flag always wins; an unset one takes the model config's `inference` value |
| `--length-scale` | config `inference.length_scale`, else `1.0` | Speech rate (length scale), in `(0, 5]` |
| `--noise-w` | config `inference.noise_w` (legacy key `noise_scale_w`), else `0.5` | Duration predictor noise scale, in `[0, 5]` (0 = deterministic) |
| `--sentence-silence` | `0.2` | Silence appended after each sentence of text, and after each phoneme_ids entry (seconds) |
| `--phoneme-silence` | | Per-phoneme silence in `phoneme:seconds` form; repeat the flag for each phoneme (e.g. `--phoneme-silence p:0.1 --phoneme-silence t:0.05`). The phoneme IDs are split after each listed phoneme, every phrase is synthesized separately, and the given seconds of silence are inserted between them (same rule as the Rust CLI). The phoneme must be in the model's `phoneme_id_map`. The joined audio has no single duration tensor, so it cannot be combined with `--output-timing` |
| `--device` | `cpu` | Inference device (cpu, cuda, coreml, directml) |
| `--streaming` | `false` | Synthesize sentence by sentence and write each sentence to stdout as raw PCM int16 (no WAV header) as soon as it is synthesized. Not with `--output-file`, `--output-dir` or `--output-timing` |
| `--output-raw` | `false` | Write raw PCM int16 to stdout (no WAV header) once each input is synthesized |
| `--batch` | | Batch file with one text line per utterance |
| `--json-input` | `false` | Boolean: read JSONL (`{phoneme_ids, speaker_id?, ...}` or `{text, language?, ...}`) from stdin. Piped stdin is also read without this flag, but only when neither `--text` nor `--batch` is given: those win over a pipe, so callers that always attach one (`docker run -i`, `subprocess.run(stdin=PIPE)`) can still use them. `--text`, `--batch` and `--json-input` are mutually exclusive. A line may give `speaker_id` and `speaker_embedding` together: a model with a `sid` input gets the id, and the embedding goes beside it (`speaker_embedding_mask` 1 when the model has one). The line's values win over `--speaker` / `--speaker-embedding`; only a missing key or `null` takes the flag's |
| `--output-timing` | | Write phoneme timing to file |
| `--timing-format` | `json` | Timing output format (json / tsv / srt) |
| `--reference-audio` | | Voice cloning input WAV; use with a compatible encoder model and the published zs-v1 preprocessing flow |
| `--speaker-embedding` | | Voice cloning: load a pre-computed model-compatible embedding (NumPy `.npy` or raw little-endian float32 `.bin`). A zero-shot model (no `speaker_embedding_mask`) gets it padded / truncated to the model's width (the graph's, else config.json's `speaker_embedding_dim`), with a warning; any other model refuses a different size with `piper-plus: speaker_embedding: wrong-dim` before inference, as does a JSONL `speaker_embedding` of the wrong size |
| `--speaker-encoder-model` | | Speaker encoder ONNX used with `--reference-audio`; its output dimension must match the loaded TTS model |
| `--model-dir` | `$PIPER_PLUS_MODEL_DIR`, else `DefaultCacheDir()` | Model cache directory. The OS-specific default is described under [Model Manager](#model-manager--モデル管理) |
| `--list-models` | | List models already downloaded in the cache |
| `--download-model` | | Download a catalog model (its `.onnx` and config) by name, or one file by HTTPS URL, into the cache and exit |
| `--version` | | Print the CLI version string and exit |
| `--custom-dict` | | Custom dictionary path (JSON v1/v2 or TSV); repeatable |
| `-q, --quiet` | `false` | Suppress informational output |
| `--debug` | `false` | Enable debug logging |
| `--no-warmup` | `false` | Skip the two warmup inferences run after loading the model (also applies to `serve`). Loading is faster and the first synthesis slower. `PIPER_PLUS_DISABLE_WARMUP=1` does the same |

### Public zs-v1 model files

For the experimental public Zero-Shot base, download the files from the
versioned `releases/zs-v1` directory and keep the matching ONNX/config pair
together:

```bash
ZS_REV=3620ed788667cb76f08bd6cf2db8152c1f4c8bd1
ZS_URL="https://huggingface.co/ayousanz/piper-plus-base/resolve/${ZS_REV}/releases/zs-v1"
mkdir -p models/zs-v1
curl -L "${ZS_URL}/base.onnx" -o models/zs-v1/base.onnx
curl -L "${ZS_URL}/base.onnx.json" -o models/zs-v1/base.onnx.json
curl -L "${ZS_URL}/config.json" -o models/zs-v1/config.json
curl -L "${ZS_URL}/campplus.onnx" -o models/zs-v1/campplus.onnx
```

Load it with `-m models/zs-v1/base.onnx -c models/zs-v1/base.onnx.json`.
Do not combine it with the legacy root `config.json` or `model.ckpt`. The
published [zs-v1 README](https://huggingface.co/ayousanz/piper-plus-base/blob/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/README.md)
contains the canonical reference-audio embedding precomputation example.
The published reference-conditioned example was verified with PyPI
`piper-plus==2.0.0`. CI run `38189966578` reports six-runtime inference from
shared Python phoneme IDs; native G2P and listening quality were excluded, and
quality approval remains false. `--model base` (or `--download-model base`)
downloads `base.onnx` and `base.onnx.json` of this pinned revision into
`{model-dir}/multilingual-zero-shot-base-zs-v1/`; `campplus.onnx` is not part
of the catalog entry, so download it as above.

With a 192-dimensional encoder such as `campplus.onnx`, `--reference-audio`
computes the embedding with the zs-v1 recipe (Kaiser resampling, Kaldi fbank,
L2 normalization) and matches the Python embedding (cosine ≥ 0.9999 in CI).
Releases up to `src/go/v0.2.0` used the legacy mel front end for every
encoder, which gives a different embedding for `campplus.onnx` (cosine 0.18);
with those, pass a precomputed `--speaker-embedding` instead.

### Errors / エラー

A failed run exits with status 1 and prints one line on stderr that starts
with `piper-plus:` and a space (no stack trace), e.g.
`piper-plus: output: missing (...) [JSONL line 1]`; a
contract error comes first and the CLI's context follows in brackets
(`docs/spec/onnx-io-signature.toml` `[runtime_feed.cli]`). Output files are
written through a temporary file and renamed, so a failed synthesis leaves
no file and does not truncate an existing one (files of earlier `--batch`
lines stay).

Invalid input stops before inference with one
`piper-plus: <field>: <code> (...)` line (the shared cases:
`tests/fixtures/onnx_io_kinds/invalid_input_cases.json`):

- a JSONL line that is not UTF-8 / JSON / an object: `jsonl: invalid-utf8` /
  `invalid-json` / `wrong-dtype`, with `[JSONL line N]` after a space (N counts blank lines);
- `phoneme_ids` missing (and no `text`) or `null`: `phoneme_ids: missing`; not
  an array of JSON integers: `wrong-dtype`; `[]`: `empty`; outside int64,
  negative or >= the model's symbol count (`num_symbols`, else the largest
  `phoneme_id_map` id + 1): `out-of-range`;
- `speaker_id` / `language_id` not a JSON integer: `wrong-dtype`; negative,
  above int64, a speaker id >= `num_speakers` (when above 1) or a language id
  outside the model's languages: `out-of-range`; `null` means not given;
- `speaker_embedding` not a flat array of finite numbers (also on a model
  without `speaker_embedding`): `speaker_embedding: wrong-dtype`; `[]` or another
  width: `wrong-dim`; `null` means not given;
- a `--language` the `language_id_map` lacks: `language_id: unknown-language-code`;
- `--config` missing / unreadable, no config beside the model:
  `config: missing` / `unreadable`; not UTF-8 JSON with an object at the top
  level: `config: invalid-json`; no `phoneme_id_map`: `config: missing-field`;
- a config.json value of the wrong JSON type (`num_speakers: "2"`, `2.0` for
  an integer, `true` for a number, a `null` map value):
  `config: wrong-dtype (<keypath> is <type>, expected <type>) [<config path>]`;
  an integer below its minimum or above 2147483647 (`audio.sample_rate: 0`,
  a negative id): `config: out-of-range (...) [<config path>]`. Keys match
  exactly (`Num_Speakers` is another key), `null` is an absent key, and the
  keys no runtime synthesizes with (`dataset`, `espeak`, `language`,
  `piper_version`, `prosody_*`, `audio.quality`) are not looked at
  (`docs/spec/inference-input-contract.toml` `[config_file.wrong_dtype]`).
  `serve` stops at startup with the same line;
- `--model` missing / not ONNX: `model: missing` / `invalid-onnx`;
- `--reference-audio` / `--speaker-encoder-model` missing (the audio is checked
  first): `speaker_audio: missing` / `speaker_encoder: missing`.

## API Reference / APIリファレンス

### Initialization / 初期化

| Function | Description |
|----------|-------------|
| `piperplus.Init(libraryPath string) error` | Initialize ONNX Runtime. If `libraryPath` is empty, uses `ONNX_RUNTIME_SHARED_LIBRARY_PATH` env var. Thread-safe; only the first call takes effect. |
| `piperplus.Shutdown() error` | Destroy the ONNX Runtime environment. Safe to call multiple times. |

### Voice / 音声モデル

| Function / Method | Description |
|-------------------|-------------|
| `piperplus.LoadVoice(ctx, modelPath, opts...) (*Voice, error)` | Load a TTS model. Config is auto-discovered. |
| `voice.Synthesize(ctx, text, opts...) (*SynthesisResult, error)` | High-level: phonemize text and run inference. Plain text is split with `SplitSentences` and inferred one sentence at a time; each sentence is followed by `SentenceSilence` (default 0.2 s, 0 = joined as they are), the last included. SSML is one unit. Blank text is `ErrEmptyText`. |
| `voice.SynthesizeFromIDs(ctx, *SynthesisRequest) (*SynthesisResult, error)` | Low-level: synthesize from pre-computed phoneme IDs. `ProsodyFeatures`, when not nil, must have one row per phoneme ID; otherwise a `*ProsodyFeaturesError` (`wrong-shape-time-dim`) is returned before inference. |
| `voice.SynthesizeStream(ctx, text, AudioSink, opts...) error` | Stream synthesis sentence by sentence to an AudioSink. |
| `voice.Config() *VoiceConfig` | Return the loaded voice configuration (read-only). |
| `voice.Capabilities() ModelCapabilities` | Return detected model capabilities (multi-speaker, multilingual, prosody). |
| `voice.Close() error` | Release all resources. Safe to call multiple times. Implements `io.Closer`. |

### SynthesisResult / 合成結果

| Method | Description |
|--------|-------------|
| `result.WriteTo(w io.Writer) (int64, error)` | Write WAV output. Implements `io.WriterTo`. |
| `result.WriteWAV(w io.Writer) error` | Convenience wrapper for `WriteTo`. |
| `result.RawPCMReader() io.Reader` | Raw PCM int16 little-endian bytes (no WAV header). |
| `result.RTF() float64` | Real-Time Factor (`InferTime / Duration`). < 1.0 = faster than real-time. |
| `result.AudioFloat32() []float32` | Convert int16 PCM back to float32 [-1.0, 1.0]. |

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `Audio` | `[]int16` | PCM samples (mono, 16-bit, peak-normalized) |
| `SampleRate` | `int` | Sample rate (e.g., 22050) |
| `Duration` | `time.Duration` | Audio duration |
| `InferTime` | `time.Duration` | Wall-clock inference time |
| `Durations` | `[]float32` | Per-phoneme durations in frames of the one inference (nil if unavailable, and nil for plain text of several sentences) |
| `PhonemeIDs` | `[]int64` | The phoneme IDs fed to the model, index-aligned with `Durations` |
| `Sentences` | `[]SentenceSpan` | Plain text through `Voice.Synthesize`: per sentence, the sample `Offset` where its speech starts in `Audio` (sentence silence and Strategy C silence before it included), its `Length`, `Durations` and `PhonemeIDs`. `result.SentenceSpans()` returns them, or one span at 0 for a single-inference result. Shift each sentence's timing by `Offset` (docs/spec/phoneme-timing-contract.toml `[concatenation]`). |

### Voice Pool / セッションプール

| Function / Method | Description |
|-------------------|-------------|
| `piperplus.NewVoicePool(modelPath, concurrency, opts...) *VoicePool` | Create a pool with bounded concurrency. Voices are created lazily and recycled. |
| `pool.Synthesize(ctx, text, opts...) (*SynthesisResult, error)` | Acquire a voice, synthesize, and return to pool. |
| `pool.SynthesizeFromIDs(ctx, *SynthesisRequest) (*SynthesisResult, error)` | Pool-managed low-level synthesis. |
| `pool.Close() error` | Close all pooled voices. Idempotent. |

### HTTP Server / HTTPサーバー

| Function / Method | Description |
|-------------------|-------------|
| `piperplus.NewServer(voice, logger) *Server` | Create an HTTP TTS server. |
| `server.Handler() http.Handler` | Return the `http.Handler` for embedding in custom servers. |
| `server.ListenAndServe(addr string) error` | Start the HTTP server. |

### Streaming / ストリーミング

| Type / Function | Description |
|-----------------|-------------|
| `AudioSink` (interface) | Receives audio chunks: `WriteAudio(samples []int16, sampleRate int) error` and `Close() error`. `Voice.SynthesizeStream` calls `WriteAudio` once per sentence, right after that sentence is synthesized (every chunk but the last ends with `SentenceSilence`), then `Close` once. SSML input is one chunk made by the SSML path of `Voice.Synthesize` (same parser and input size limit). |
| `piperplus.NewWriterAudioSink(w io.Writer) *WriterAudioSink` | Wraps an `io.Writer` to write raw PCM int16 LE bytes. |

### Model Manager / モデル管理

| Function / Method | Description |
|-------------------|-------------|
| `piperplus.NewModelManager(cacheDir, logger) *ModelManager` | Create a model manager. Uses platform default cache dir if empty. |
| `piperplus.DefaultCacheDir() string` | Platform-specific cache: `~/Library/Application Support/piper-plus/models` (macOS), `~/.local/share/piper-plus/models` (Linux), `%APPDATA%\piper-plus\models` (Windows). Override with `PIPER_PLUS_MODEL_DIR`. |
| `manager.ListModels() ([]ModelInfo, error)` | List all cached `.onnx` models. |
| `manager.FindModel(name) (string, error)` | Locate a model by name in the cache. |
| `manager.DownloadModel(ctx, url) (string, error)` | Download a model to the cache (atomic write). |
| `manager.ResolveVoice(ctx, name) (string, error)` | `.onnx` path of a catalog voice named by key or alias, downloaded when not cached. Returns `ErrVoiceNotInCatalog` for other names. |
| `manager.DownloadVoice(ctx, entry) (string, error)` | Download every file of a catalog voice from its Hugging Face repo (at the catalog revision, else `main`) into `{cacheDir}/{key}/`. Files already there are kept; for a pinned revision a size different from the catalog is an error. |
| `manager.CachedVoice(entry) (string, bool)` / `manager.VoiceDir(entry) string` | The cached `.onnx` of a catalog voice, and its directory `{cacheDir}/{key}`. |
| `piperplus.CatalogNames() []string` | Every catalog key and alias. |

### Timing / タイミング

| Function / Method | Description |
|-------------------|-------------|
| `piperplus.DurationsToTiming(durations, tokens, sampleRate, hopLength) (*TimingResult, error)` | Convert per-phoneme duration frames to timestamps. |
| `timing.ToJSON() ([]byte, error)` | Pretty-printed JSON output. |
| `timing.ToTSV() string` | Tab-separated values with header. |

### JSONL Input / JSONL入力

| Function | Description |
|----------|-------------|
| `piperplus.ParseJSONLLine(line []byte) (*JSONLInput, error)` | Parse a single JSONL line. Must contain `phoneme_ids` or `text`. |
| `piperplus.ReadJSONL(ctx, io.Reader) (<-chan *JSONLInput, <-chan error)` | Read JSONL from a reader into channels. Empty lines and `//` comments are skipped. |
| `input.ToSynthesisRequest(defaults) *SynthesisRequest` | Convert JSONL input to a synthesis request. |

A `phoneme_ids` line may carry `prosody_features`, one A1/A2/A3 entry per phoneme id. Each entry is an object `{"a1": -2, "a2": 1, "a3": 5}` (what `piper_train.infer_onnx --text` writes; unknown keys are ignored), an array `[-2, 1, 5]`, or `null` (= `[0, 0, 0]`), and the forms may be mixed within a line. A missing or `null` field means no prosody (zeros are fed when the model has the `prosody_features` input). The field is checked when the line is parsed: a wrong element count or a malformed entry is a `*ProsodyFeaturesError` whose message starts with `piper-plus: prosody_features:` and carries the code (`not-a-list`, `wrong-shape-time-dim`, `wrong-shape-feature-dim`, `invalid-element`). `text` lines ignore the field. Short-text padding adds zero rows for the inserted pad ids. Spec: `docs/spec/inference-input-contract.toml` `[prosody_features.jsonl]`. The CLI (`--json-input`, piped stdin and JSON lines in `--batch`) parses lines the same way.

```jsonl
{"phoneme_ids": [1, 10, 0, 2], "prosody_features": [null, {"a1": 0, "a2": 1, "a3": 5}, [0, 0, 0], null]}
```

## Configuration Options / 設定オプション

### LoadOption (for `LoadVoice`)

| Function | Description |
|----------|-------------|
| `WithConfig(path string)` | Set an explicit config.json path. If omitted, auto-discovered from: `model.onnx.json` sidecar, then `config.json` in the model directory. |
| `WithDevice(device string)` | Set inference device (default: `"cpu"`). See GPU Support below. |
| `WithLogger(logger *slog.Logger)` | Set a custom structured logger. |
| `WithNoWarmup()` | Skip the warmup. By default `LoadVoice` runs two dummy inferences (100 phonemes, scales `[0.4, 1.0, 0.5]`) after loading, so the first `Synthesize` call is not slowed by ONNX Runtime's lazy initialization. A warmup failure is logged and never fails the load. |

### SynthesisOption (for `Synthesize`)

| Function | Default | Description |
|----------|---------|-------------|
| `WithLanguage(lang string)` | `""` | Target language code (ja, en, zh, ko, es, fr, pt, sv). |
| `WithSpeakerID(id int64)` | `0` | Speaker ID for multi-speaker models. A negative id, or one >= config.json's `num_speakers` when that is above 1, fails before inference with `piper-plus: speaker_id: out-of-range`. |
| `WithNoiseScale(v float32)` | config `inference.noise_scale`, else `0.4` | Generation noise scale (higher = more variation). |
| `WithLengthScale(v float32)` | config `inference.length_scale`, else `1.0` | Speech rate (< 1.0 = faster, > 1.0 = slower). |
| `WithNoiseW(v float32)` | config `inference.noise_w`, else `0.5` | Duration predictor noise scale. |
| `WithSentenceSilence(seconds float64)` | `0.2` | Silence after each sentence: `Synthesize` after every sentence, the last included; `SynthesizeStream` between sentences. |

A scale option that is given always wins, even when it equals the fallback;
one that is not given takes config.json's `inference` section, then
`DefaultNoiseScale` / `DefaultLengthScale` / `DefaultNoiseW` (0.4 / 1.0 / 0.5).
`ResolveSynthesisOptions(config, opts...)` returns the values `Synthesize`,
`SynthesizeStream`, the HTTP server and the CLI use.

## GPU Support / GPUサポート

Pass a device string to `WithDevice()` or the `--device` CLI flag. If the requested provider is unavailable, the engine falls back to CPU automatically.

| Device string | Provider | Notes |
|---------------|----------|-------|
| `cpu` | CPU | Default. No additional dependencies. |
| `cuda` | CUDA | Requires CUDA-enabled ONNX Runtime build. |
| `cuda:N` | CUDA | Use GPU device N (e.g., `cuda:1`). |
| `coreml` | CoreML | macOS only. |
| `directml` | DirectML | Windows only. |
| `directml:N` | DirectML | Use GPU device N. |
| `tensorrt` | TensorRT | Requires TensorRT-enabled ONNX Runtime build. |
| `tensorrt:N` | TensorRT | Use GPU device N. |
| `auto` | Auto-detect | Tries CUDA, CoreML, DirectML in order, falls back to CPU. |

```go
// GPU example
voice, err := piperplus.LoadVoice(ctx, "model.onnx",
    piperplus.WithDevice("cuda"),
)
```

## HTTP API

Start the server:

```go
srv := piperplus.NewServer(voice, logger)
log.Fatal(srv.ListenAndServe(":8080"))
```

### Endpoints

#### `GET/POST /synthesize`

Synthesize text to WAV audio.

**GET query parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `text` | string | Text to synthesize (required) |
| `lang` | string | Language code |
| `speaker` | int | Speaker ID |
| `noise_scale` | float | Generation noise, in `[0, 5]` (omitted: config `inference.noise_scale`, else 0.4) |
| `length_scale` | float | Speech rate, in `(0, 5]` (omitted: config `inference.length_scale`, else 1.0) |
| `noise_w` | float | Duration predictor noise, in `[0, 5]` (omitted: config `inference.noise_w`, else 0.5) |

**POST JSON body:**

```json
{
  "text": "Hello, world!",
  "language": "en",
  "speaker_id": 0,
  "noise_scale": 0.4,
  "length_scale": 1.0,
  "noise_w": 0.5
}
```

**Response:** `audio/wav` (200) or `application/json` `{"error": "..."}`. An error of the request's input is 400 with the one contract line as the error, before inference: a scale outside its range (including an explicit `length_scale` of 0) or not a number (`piper-plus: scales: <code>`), a `speaker` / `speaker_id` that is not an integer (`piper-plus: speaker_id: wrong-dtype`; a JSON `"1"`, `true` or `1.7` too) or is negative / >= `num_speakers` (`out-of-range`), and a language the model's `language_id_map` lacks (`piper-plus: language_id: unknown-language-code`). A model without a float32 `output` is 500 with `piper-plus: output: missing` / `wrong-dtype`; any other failure is 500 `synthesis failed` (`docs/spec/onnx-io-signature.toml` `[runtime_feed.http]`). The CLI flags, `Synthesize`, `SynthesizeStream` and `SynthesizeFromIDs` reject the same inputs the same way.

```bash
# GET example
curl "http://localhost:8080/synthesize?text=Hello&lang=en" -o output.wav

# POST example
curl -X POST http://localhost:8080/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello","language":"en"}' \
  -o output.wav
```

#### `GET /health`

Returns `{"status": "ok"}`.

#### `GET /info`

Returns model information:

```json
{
  "num_speakers": 571,
  "num_languages": 6,
  "languages": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5},
  "capabilities": {
    "HasSpeakerID": true,
    "HasLanguageID": true,
    "HasProsody": true,
    "HasDurationOutput": true
  },
  "sample_rate": 22050
}
```

## Docker / Dockerでの使用

### Build (multi-arch / マルチアーキテクチャ)

```bash
# Native build (host arch) — produces a locally runnable image tag
docker build -t piper-plus-go -f src/go/docker/Dockerfile .

# Cross-platform single-arch build via buildx, loaded into the local image store
# (use --load for "docker run" usability; --load is incompatible with multi-platform)
docker buildx build \
  --platform linux/arm64 \
  -t piper-plus-go \
  --load \
  -f src/go/docker/Dockerfile .

# Cross-platform multi-arch build that pushes directly to a registry
# (--push is required when --platform lists more than one platform)
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t <registry>/piper-plus-go:latest \
  --push \
  -f src/go/docker/Dockerfile .
```

The Dockerfile uses `TARGETARCH` (multi-arch ready, PR #366) so the same Dockerfile builds amd64 and arm64 images. The runtime stage downloads the architecture-matching ONNX Runtime tarball automatically.

### Run

```bash
# Single utterance
docker run -v /path/to/models:/models \
  piper-plus-go -m /models/model.onnx -t "Hello" -f /models/output.wav

# HTTP server mode — see "serve subcommand" below
docker run -p 8080:8080 -v /path/to/models:/models \
  piper-plus-go serve -m /models/model.onnx --addr :8080
```

The Dockerfile uses a multi-stage build: a Debian-based Go builder that compiles OpenJTalk from source for Japanese G2P support, and a `debian:trixie-slim` runtime with ONNX Runtime `v1.24.4`. Override `ORT_VERSION` for other ONNX Runtime versions, and `TARGETARCH` is honored automatically by `docker buildx`.

## `serve` subcommand / `serve` サブコマンド

The CLI binary doubles as an HTTP server when invoked with `serve` as the first argument. Endpoints (`/synthesize`, `/health`, `/info`) are described in [HTTP API](#http-api) below.

```bash
# Local serve (host)
piper-plus serve -m model.onnx --addr :8080

# Custom dictionary
piper-plus serve -m model.onnx --addr :8080 --custom-dict dict.json

# In Docker (port-forwarded)
docker run -p 8080:8080 -v /path/to/models:/models \
  piper-plus-go serve -m /models/model.onnx --addr :8080
```

| Flag | Default | Description |
|------|---------|-------------|
| `--addr` | `:8080` | HTTP listen address |
| `-m, --model` | (required) | ONNX model path |
| `-c, --config` | auto-detected | `config.json` path |
| `--custom-dict` | | Custom dictionary path (JSON v1/v2 or TSV); repeatable |
| `--device` | `cpu` | Inference device (`cpu`, `cuda`, `coreml`, `directml`) |
| `--model-dir` | | Model cache directory override |
| `-q, --quiet` / `--debug` | `false` | Logging level |

`--addr` is the only `serve`-specific flag. The other flags in this table are
persistent root flags, so they are shared with the synthesis mode; synthesis-only
flags such as `--text`, `--language`, or `--noise-scale` are not available to `serve`.

## Environment Variables / 環境変数

| Variable | Description |
|----------|-------------|
| `ONNX_RUNTIME_SHARED_LIBRARY_PATH` | Path to the ONNX Runtime shared library. Required unless passed to `Init()`. |
| `PIPER_PLUS_DEFAULT_MODEL` | Default model path when `--model` is not specified. |
| `PIPER_PLUS_DEFAULT_CONFIG` | Default config.json path. Used when no explicit config is provided and no sidecar/directory config is found. |
| `PIPER_PLUS_MODEL_DIR` | Override the default model cache directory for `ModelManager`. |
| `PIPER_PLUS_DISABLE_WARMUP` | `1`, `true` or `yes` (case-insensitive, surrounding whitespace ignored) skips the load-time warmup, like `--no-warmup` / `WithNoWarmup()`. |
| `PIPER_PLUS_INTRA_THREADS` | ONNX Runtime intra-op thread count. An integer is clamped to 1-4 (0 and negative values become 1); any other value is ignored with a warning. Unset: `min(logical cores / 2, 4)`. The session also uses 1 inter-op thread, `ORT_ENABLE_ALL` and sequential execution ([ORT session contract](../../docs/spec/ort-session-contract.toml)). |
| `PIPER_PLUS_G2P_PARALLELISM` | Sentence-parallel G2P workers. An integer `<= 1` selects the serial path; `>= 2` sets the worker count (capped at the number of sentences); any other value, or unset, selects auto: `min(sentences, max(2, cores / 2), 4)`. |

## Error Types / エラー型

| Type | Description |
|------|-------------|
| `ModelLoadError` | Model loading failure (wraps underlying error). `Code` `missing` / `invalid-onnx`: `piper-plus: model: <code> (<path>: <reason>)`. |
| `ConfigError` | Configuration file error. `Code` `missing` / `unreadable` / `invalid-json` / `missing-field` (no `phoneme_id_map`): `piper-plus: config: <code> (<path>: <reason>)`; `wrong-dtype` / `out-of-range` (a value of the wrong JSON type, an integer outside its range): `piper-plus: config: <code> (<keypath> is ..., expected ...) [<path>]`, matched by `errors.Is(err, ErrConfigWrongDtype)` / `ErrConfigOutOfRange`; other validation errors keep the `piperplus: config error` form. |
| `PhonemeIDsError` | `piper-plus: phoneme_ids: <code>`: a JSONL `phoneme_ids` that is `missing`, `empty`, not integers (`wrong-dtype`), or an id outside int64 / negative / >= the model's symbol count (`out-of-range`; `SynthesizeFromIDs` checks the symbol count too). |
| `JSONLLineError` | `piper-plus: jsonl: <code>`: a JSONL line that is not UTF-8 (`invalid-utf8`), not JSON (`invalid-json`) or not an object (`wrong-dtype`). |
| `LanguageCodeError` | `piper-plus: language_id: unknown-language-code (...)`: a language code the `language_id_map` lacks. Wraps `ErrUnsupportedLang`. |
| `InputFileError` | `piper-plus: speaker_audio: missing` / `piper-plus: speaker_encoder: missing`: a voice cloning file that is not there (`EncodeFile`, `NewSpeakerEncoder`, `CheckSpeakerAudioFile`, `CheckSpeakerEncoderFile`). |
| `InferenceError` | ONNX Runtime inference error. |
| `PhonemeError` | Phonemization error for a specific language/phoneme. |
| `PhonemeIDNotFoundError` | Missing phoneme in the ID map. |
| `ProsodyFeaturesError` | Malformed `prosody_features` in a JSONL line; `Code` is one of the `ProsodyErr*` constants. |
| `JSONLIDError` | `speaker_id` / `language_id` in a JSONL line that is not a JSON integer >= 0 (`piper-plus: speaker_id: wrong-dtype` / `out-of-range`), and a speaker id the voice refuses (negative, or >= config.json's `num_speakers` when that is above 1). |
| `SpeakerEmbeddingError` | `piper-plus: speaker_embedding: <code>`. `wrong-dtype`: a JSONL `speaker_embedding` that is not a flat array of finite numbers. `wrong-dim`: a caller embedding (an empty, non-nil one included; nil is no embedding) whose size is not the model's `speaker_embedding` width (`Voice.SpeakerEmbeddingDim()`), returned before inference. `dim-unknown` / `config-dim-mismatch` / `invalid-config-dim`: `LoadVoice` fails because the width cannot be resolved (a dynamic graph width needs config.json's `speaker_embedding_dim`; a static one must match it; the value must be a positive JSON integer). |
| `OutputDtypeError` | The model's `output` (audio) is not float32 (`piper-plus: output: wrong-dtype`). |
| `OutputMissingError` | The model has no output named `output` (`piper-plus: output: missing`); no other output is read as the audio. |
| `DurationsError` | Why a model gives no durations (so no phoneme timing): `piper-plus: durations: wrong-dtype` (the `durations` output is not float32; it is ignored), `missing` or `unavailable` (`Voice.DurationsUnavailable()`). The CLI's `--output-timing` then writes the audio, prints one such line per timing file not written (also with `--quiet`) and exits 0. |
| `SpeakerEmbeddingFileError` | `LoadSpeakerEmbeddingFile`: `piper-plus: speaker_embedding: file-not-found` or `unreadable` (a directory, a broken `.npy`, a raw file whose size is not a multiple of 4, a file with no values). The CLI checks `--speaker-embedding` before loading the model. |

**Sentinel errors:**

| Error | Description |
|-------|-------------|
| `ErrModelClosed` | Voice has been closed. |
| `ErrEmptyText` | Empty text passed to Synthesize. |
| `ErrEmptyPhonemeIDs` | Empty phoneme_ids passed to inference. |
| `ErrUnsupportedLang` | Unsupported language code. |
| `ErrPoolClosed` | VoicePool has been closed. |
| `ErrConfigWrongDtype` / `ErrConfigOutOfRange` | A `ConfigError` of code `wrong-dtype` / `out-of-range` (`errors.Is`). |
| `ErrUnsupportedPhonemeType` | config.json's `phoneme_type` is not `openjtalk`, `bilingual` or `multilingual` (`piper-plus: config: unsupported-phoneme-type`, wrapped in a `ConfigError`). An absent `phoneme_type` means `multilingual`; `espeak`, `text`, other values, other casing and a value that is not a string (`null`, a number) fail when the voice is loaded. |

## Project Structure / プロジェクト構造

```text
src/go/
  go.mod                          # Module: github.com/ayutaz/piper-plus/src/go
  go.sum
  cmd/
    piper-plus/
      main.go                     # CLI application (cobra)
      serve.go                    # `serve` subcommand (HTTP server)
  piperplus/
    doc.go                        # Package documentation
    init.go                       # Init() / Shutdown() — ONNX Runtime lifecycle
    voice.go                      # Voice type, LoadVoice(), Close()
    synthesize.go                 # Synthesize(), phonemizer integration
    engine.go                     # OnnxEngine — ONNX session management
    options.go                    # LoadOption, SynthesisOption (functional options)
    config.go                     # VoiceConfig, LoadConfig(), FindConfigPath()
    device.go                     # DeviceType, ParseDevice(), GPU provider setup
    wav.go                        # SynthesisResult, WAV encoding, peak normalization
    streaming.go                  # AudioSink, SynthesizeStream(), crossfade
    pool.go                       # VoicePool — concurrent session pooling
    server.go                     # HTTP TTS server
    jsonl.go                      # JSONL input parsing
    text_splitter.go              # SplitSentences() — multilingual sentence splitting
    timing.go                     # Phoneme timing (DurationsToTiming)
    short_text.go                 # Short-text strategies A/B/C
    phoneme_silence.go            # Per-phoneme silence insertion
    speaker_encoder.go            # Speaker encoder + embedding file loading
    dict_loader.go                # Dictionary path discovery
    voice_catalog.go              # Voice catalog entries / aliases
    model_manager.go              # ModelManager — download, cache, discovery
    errors.go                     # Error types and sentinel errors
    ssml/                         # SSML basic profile parser
    internal/parallelism/         # G2P parallelism helpers
    *_test.go                     # Unit tests
    testdata/                     # Test fixtures (config JSONs)
  phonemize/                      # Separate module (own go.mod), see phonemize/README.md
    phonemizer.go                 # Phonemizer interface, TokensToIDs, PostProcessIDs
    multilingual.go               # MultilingualPhonemizer — language routing
    unicode_detect.go             # UnicodeLanguageDetector — script-based detection
    pua.go                        # PUA (Private Use Area) token mapping
    dict.go / custom_dict.go      # Custom dictionaries
    english.go                    # English phonemizer
    japanese.go                   # Japanese phonemizer (OpenJTalk, `openjtalk` build tag)
    chinese.go                    # Chinese phonemizer (+ chinese_loanword.go for ZH-EN)
    korean.go                     # Korean phonemizer
    spanish.go                    # Spanish phonemizer
    french.go                     # French phonemizer
    portuguese.go                 # Portuguese phonemizer (pt-BR / pt-PT)
    swedish.go                    # Swedish phonemizer
    *_test.go                     # Unit tests
  docker/
    Dockerfile                    # Multi-stage build (Go + ONNX Runtime)
    .dockerignore
  examples/
    basic/                        # Basic synthesis example
    batch/                        # Batch processing example
    pool/                         # VoicePool concurrency example
    server/                       # HTTP server example
    streaming/                    # Streaming synthesis example
```

## Config Resolution / 設定ファイルの探索順序

When no explicit config path is provided, `LoadVoice` searches in this order:

1. `--config` flag or `WithConfig()` option (must exist)
2. `PIPER_PLUS_DEFAULT_CONFIG` environment variable (if set and file exists)
3. `{modelPath}.json` sidecar (e.g., `model.onnx.json`)
4. `{modelDir}/config.json`

## License / ライセンス

MIT
